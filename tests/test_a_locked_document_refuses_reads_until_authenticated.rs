//! A document encrypted with a user password, opened without it, is locked:
//! its text, conversions and spans are an `EncryptedPdf` error, not empty
//! output that reads as a blank document. Once authenticated it reads; a
//! document whose user password is empty opens and reads without one.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::error::Error;
use pdf_oxide::writer::{DocumentBuilder, PageSize};
use pdf_oxide::PdfDocument;

fn encrypted(user: &str) -> Vec<u8> {
    let mut builder = DocumentBuilder::new();
    builder
        .page(PageSize::Letter)
        .at(72.0, 720.0)
        .text("locked text")
        .done();
    let mut editor = DocumentEditor::from_bytes(builder.build().unwrap()).unwrap();
    let config =
        EncryptionConfig::new(user, "owner-secret").with_algorithm(EncryptionAlgorithm::Aes256);
    editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .unwrap()
}

fn locked(result: pdf_oxide::error::Result<impl std::fmt::Debug>) -> bool {
    matches!(result, Err(Error::EncryptedPdf))
}

#[test]
fn test_every_text_read_of_a_locked_document_is_an_encryption_error() {
    let doc = PdfDocument::from_bytes(encrypted("user-secret")).unwrap();
    let o = ConversionOptions::default();
    assert!(locked(doc.extract_text(0)), "extract_text");
    assert!(locked(doc.extract_text_with_options(0, &o)), "extract_text_with_options");
    assert!(locked(doc.to_markdown(0, &o)), "to_markdown");
    assert!(locked(doc.to_html(0, &o)), "to_html");
    assert!(locked(doc.to_plain_text(0, &o)), "to_plain_text");
    assert!(locked(doc.to_markdown_all(&o)), "to_markdown_all");
    assert!(locked(doc.to_html_all(&o)), "to_html_all");
    assert!(locked(doc.to_plain_text_all(&o)), "to_plain_text_all");
    assert!(locked(doc.extract_spans(0)), "extract_spans");
}

#[test]
fn test_an_authenticated_document_reads() {
    let doc = PdfDocument::from_bytes(encrypted("user-secret")).unwrap();
    assert!(doc.authenticate(b"user-secret").unwrap());
    assert!(doc.extract_text(0).unwrap().contains("locked text"));
}

#[test]
fn test_an_empty_user_password_opens_without_one() {
    let doc = PdfDocument::from_bytes(encrypted("")).unwrap();
    assert!(doc.extract_text(0).unwrap().contains("locked text"));
}
