//! `PdfDocument::open_with_password` is the dedicated password entry: it
//! opens an encrypted file with its user or owner password, refuses a
//! password that does not open it instead of returning a document that reads
//! as ciphertext, and opens a file that is not encrypted.

use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::error::Error;
use pdf_oxide::writer::{DocumentBuilder, PageSize};
use pdf_oxide::PdfDocument;

fn plain_pdf() -> Vec<u8> {
    let mut builder = DocumentBuilder::new();
    builder
        .page(PageSize::Letter)
        .at(72.0, 720.0)
        .text("locked text")
        .done();
    builder.build().expect("build")
}

fn write(dir: &tempfile::TempDir, name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, bytes).expect("write");
    path
}

fn encrypted_pdf() -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(plain_pdf()).expect("open");
    let config = EncryptionConfig::new("user-secret", "owner-secret")
        .with_algorithm(EncryptionAlgorithm::Aes256);
    editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .expect("save encrypted")
}

#[test]
fn test_the_user_and_the_owner_password_open_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(&dir, "locked.pdf", &encrypted_pdf());
    for password in ["user-secret", "owner-secret"] {
        let doc = PdfDocument::open_with_password(&path, password).expect("opens");
        assert!(doc.extract_text(0).unwrap().contains("locked text"));
    }
}

#[test]
fn test_a_wrong_password_is_an_error_not_a_document() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(&dir, "locked.pdf", &encrypted_pdf());
    let refused = PdfDocument::open_with_password(&path, "wrong");
    assert!(matches!(refused, Err(Error::EncryptedPdf)), "{:?}", refused.err());
}

#[test]
fn test_a_file_that_is_not_encrypted_opens() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(&dir, "plain.pdf", &plain_pdf());
    let doc = PdfDocument::open_with_password(&path, "anything").expect("opens");
    assert!(doc.extract_text(0).unwrap().contains("locked text"));
}
