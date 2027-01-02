//! The key of an encrypted file is made with hashes, and a crypto policy that
//! denies one of them denies the file. The policy is set once a process, so this
//! binary has one test.
#![cfg(feature = "signatures")]

mod common;

use common::one_page;
use pdf_oxide::crypto::set_policy;
use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::encryption::{CertSubFilter, CertificateEncryption, RecipientInfo};
use pdf_oxide::signatures::SigningCredentials;
use pdf_oxide::PdfDocument;

#[test]
fn test_a_file_is_refused_whose_key_needs_a_denied_hash() {
    let policy = "compat;deny:sha384@read;deny:sha1@write";
    set_policy(policy.parse().expect("policy")).expect("set");
    let denied = |what: &str| {
        format!("Unsupported feature: the active crypto SecurityPolicy (mode=compat) denies {what}")
    };

    // Revision 6 makes its keys with SHA-256, SHA-384 and SHA-512 (ISO 32000-2,
    // Algorithm 2.B).
    let config = EncryptionConfig::new("", "owner").with_algorithm(EncryptionAlgorithm::Aes256);
    let saved = DocumentEditor::from_bytes(one_page("BT /F1 12 Tf 72 700 Td (Hello) Tj ET"))
        .and_then(|mut e| e.save_to_bytes_with_options(SaveOptions::with_encryption(config)))
        .expect("writing is allowed");
    let text = PdfDocument::from_bytes(saved).and_then(|document| document.extract_text(0));
    assert_eq!(text.unwrap_err().to_string(), denied("sha384 for read"));

    // ISO 32000-1:2008 §7.6.4.3.2: a 128-bit key for recipients is a SHA-1, and
    // a 256-bit one a SHA-256.
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("the test certificate");
    let credentials = SigningCredentials::from_pkcs12(&p12, "testpass").expect("credentials");
    let for_recipient = |sub_filter| {
        CertificateEncryption::new()
            .add_recipient(RecipientInfo::from_der(&credentials.certificate).expect("recipient"))
            .sub_filter(sub_filter)
            .build()
            .err()
            .map(|e| e.to_string())
    };
    assert_eq!(for_recipient(CertSubFilter::Pkcs7S4), Some(denied("sha1 for write")));
    assert_eq!(for_recipient(CertSubFilter::Pkcs7S5), None);
}
