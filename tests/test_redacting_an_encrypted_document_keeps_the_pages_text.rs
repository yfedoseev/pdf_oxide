//! Redacting a page of an encrypted document reads the page's content
//! decrypted, as extraction does (ISO 32000-1:2008 §7.6.2: a stream is
//! decrypted before its filters are applied), and keeps what the regions do
//! not cover.
//!
//! The fixture is built in code: a one-page PDF with two words, saved with
//! AES-128 encryption and an empty user password, so it opens without one,
//! as a document protected only against editing does.
//!
//! Expected: a region over empty space removes nothing and the page keeps
//! its text; a region over one word removes that word and keeps the other.
//! A content stream that cannot be read fails the call: a page is never
//! rewritten from content that was not read.
#![cfg(not(feature = "fips"))]

use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::redaction::RedactionOptions;
use pdf_oxide::writer::{DocumentBuilder, PageSize};
use pdf_oxide::PdfDocument;

fn encrypted_page() -> Vec<u8> {
    let mut builder = DocumentBuilder::new();
    {
        let page = builder.page(PageSize::Letter);
        page.at(72.0, 720.0)
            .text("KEEPME")
            .at(72.0, 600.0)
            .text("TAKEME")
            .done();
    }
    let plain = builder.build().expect("build");
    let mut editor = DocumentEditor::from_bytes(plain).expect("open plain");
    let config =
        EncryptionConfig::new("", "owner-password").with_algorithm(EncryptionAlgorithm::Aes128);
    editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .expect("save encrypted")
}

/// The page's text after redacting `rect` and saving.
fn redacted_text(rect: [f32; 4]) -> String {
    let source = encrypted_page();
    assert!(PdfDocument::from_bytes(source.clone())
        .unwrap()
        .is_encrypted());
    let mut editor = DocumentEditor::from_bytes(source).expect("open");
    editor.add_redaction(0, rect, None).expect("queue");
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("redact");
    let saved = editor.save_to_bytes().expect("save");
    PdfDocument::from_bytes(saved)
        .expect("reopen")
        .extract_text(0)
        .expect("text")
}

#[test]
fn test_a_region_over_empty_space_leaves_an_encrypted_pages_text() {
    let text = redacted_text([300.0, 300.0, 310.0, 310.0]);
    assert!(text.contains("KEEPME") && text.contains("TAKEME"), "{text:?}");
}

#[test]
fn test_a_region_over_a_word_of_an_encrypted_page_takes_only_that_word() {
    let text = redacted_text([70.0, 595.0, 140.0, 615.0]);
    assert!(!text.contains("TAKEME"), "the word was not redacted: {text:?}");
    assert!(text.contains("KEEPME"), "the other word was lost: {text:?}");
}
