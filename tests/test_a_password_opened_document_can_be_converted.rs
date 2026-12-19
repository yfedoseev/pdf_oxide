//! A document opened with its password can be converted to PDF/A. The
//! conversion edits a second copy of the document made from the same bytes;
//! that copy has to carry the password's access too, or the writer refuses
//! it as encrypted and unreadable (ISO 32000-1 §7.6.1).
#![cfg(not(feature = "fips"))]

use pdf_oxide::compliance::{convert_to_pdf_a, PdfALevel};
use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::writer::{DocumentBuilder, PageSize};
use pdf_oxide::PdfDocument;

const TEXT: &str = "Readable after the conversion";
const PASSWORD: &str = "user-secret";

fn encrypted_document() -> Vec<u8> {
    let mut builder = DocumentBuilder::new();
    builder
        .page(PageSize::Letter)
        .at(72.0, 720.0)
        .text(TEXT)
        .done();
    let plain = builder.build().expect("build");
    let mut editor = DocumentEditor::from_bytes(plain).expect("open");
    let config =
        EncryptionConfig::new(PASSWORD, "owner-secret").with_algorithm(EncryptionAlgorithm::Aes128);
    editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .expect("encrypt")
}

#[test]
fn test_a_document_opened_with_its_password_converts_and_keeps_its_text() {
    let mut doc = PdfDocument::from_bytes(encrypted_document()).expect("parse");
    assert!(doc.is_encrypted());
    assert!(doc.authenticate(PASSWORD.as_bytes()).expect("authenticate"));

    convert_to_pdf_a(&mut doc, PdfALevel::A2b).expect("a password-opened document converts");

    let text = doc.extract_text(0).expect("the converted document reads");
    assert!(text.contains(TEXT), "converted text: {text:?}");
}

#[test]
fn test_a_document_not_yet_opened_with_its_password_is_refused_not_written_unreadable() {
    let mut doc = PdfDocument::from_bytes(encrypted_document()).expect("parse");
    let refused = convert_to_pdf_a(&mut doc, PdfALevel::A2b);
    assert!(
        matches!(refused, Err(pdf_oxide::Error::EncryptedPdf)),
        "refused for the wrong reason: {refused:?}"
    );
}
