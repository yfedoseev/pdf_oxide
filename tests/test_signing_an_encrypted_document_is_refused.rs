//! The objects a signature adds would be written in the clear behind an encrypted file, which
//! ISO 32000-1:2008 §7.6.1 does not allow: the strings and streams of a file are encrypted or
//! not as a whole. A reader of such a file could show other text than was signed, so the
//! file is refused.
#![cfg(feature = "signatures")]

mod common;

use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::signatures::{
    sign_pdf_bytes, sign_pdf_bytes_pades, PadesLevel, RevocationMaterial, SignOptions,
    SigningCredentials,
};
use pdf_oxide::PdfDocument;

#[test]
fn test_signing_an_encrypted_document_is_refused() {
    let plain = common::one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET");
    // No password opens it, so nothing but the encryption stands in the way.
    let config = EncryptionConfig::new("", "owner").with_algorithm(EncryptionAlgorithm::Aes256);
    let encrypted = DocumentEditor::from_bytes(plain.clone())
        .unwrap()
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .unwrap();
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").unwrap();
    let credentials = SigningCredentials::from_pkcs12(&p12, "testpass").unwrap();
    let material = RevocationMaterial::default();
    let refusals = |pdf: &[u8]| {
        let document = PdfDocument::from_bytes(pdf.to_vec()).unwrap();
        assert_eq!(document.extract_text(0).unwrap(), "Hi");
        let options = SignOptions::default;
        [
            sign_pdf_bytes(pdf, &credentials, options()),
            sign_pdf_bytes_pades(pdf, &credentials, options(), PadesLevel::BB, None, &material),
        ]
        .map(|signed| signed.err().map(|error| error.to_string()))
    };
    assert_eq!(refusals(&plain), [None, None]);
    let refused = Some(
        "Unsupported feature: extending an encrypted document: the objects of the update would \
         be written unencrypted"
            .to_string(),
    );
    assert_eq!(refusals(&encrypted), [refused.clone(), refused]);
}
