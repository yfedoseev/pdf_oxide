//! A crypt filter with no `/CFM` does not decrypt.
//!
//! ISO 32000-1 §7.6.5, Table 25: `/CFM` defaults to `None`, under which the
//! reader does not decrypt the data itself; only `V2` (RC4) and `AESV2`
//! (AES-128) select Algorithm 1. An omitted `/CFM` was decrypted as
//! AES-128, while an explicit `/CFM /None` failed the whole document. Both
//! now mean the same thing, as in pdf.js.

// Revision 4 security needs the legacy algorithms (MD5, RC4).
#![cfg(legacy_crypto)]

use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::writer::{DocumentBuilder, PageSize};
use pdf_oxide::PdfDocument;

/// An AES-128 (V 4, `/CFM /AESV2`) file whose page says "Hello".
fn aes_file() -> Vec<u8> {
    let plain = {
        let mut b = DocumentBuilder::new();
        {
            let page = b.page(PageSize::Letter);
            page.at(72.0, 720.0).text("Hello").done();
        }
        b.build().expect("plain")
    };
    let mut editor = DocumentEditor::from_bytes(plain).expect("open");
    let config = EncryptionConfig::new("", "owner").with_algorithm(EncryptionAlgorithm::Aes128);
    editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .expect("encrypt")
}

/// `bytes` with its `/CFM /AESV2` entry replaced by `with`, padded with
/// spaces to the same length so every offset holds.
fn with_cfm(bytes: &[u8], with: &str) -> Vec<u8> {
    let pat = b"/CFM /AESV2";
    let at = bytes
        .windows(pat.len())
        .position(|w| w == pat)
        .expect("the writer's crypt filter names its method");
    let mut out = bytes.to_vec();
    let mut replacement = with.as_bytes().to_vec();
    replacement.resize(pat.len(), b' ');
    out[at..at + pat.len()].copy_from_slice(&replacement);
    out
}

fn text(bytes: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(bytes).expect("parses");
    let _ = doc.authenticate(b"");
    doc.extract_text(0).unwrap_or_default()
}

#[test]
fn test_omitted_and_explicit_none_methods_agree_and_do_not_decrypt() {
    let file = aes_file();
    // **The control.** The method named, the text decrypts.
    assert!(text(file.clone()).contains("Hello"));
    let omitted = text(with_cfm(&file, ""));
    let none = text(with_cfm(&file, "/CFM /None"));
    assert_eq!(omitted, none, "an omitted /CFM is /None");
    assert!(!omitted.contains("Hello"), "the data is not decrypted: {omitted:?}");
}
