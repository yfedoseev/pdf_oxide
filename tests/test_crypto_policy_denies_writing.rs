//! What a crypto policy denies for writing is refused where it is written: no
//! signature is made over that hash, no file is saved under that cipher. The
//! policy is set once a process, so this binary has one test.
#![cfg(feature = "signatures")]

mod common;

use common::one_page;
use pdf_oxide::crypto::set_policy;
use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::signatures::{
    verify_signer_detached, DigestAlgorithm, PdfSigner, SignOptions, SignatureSubFilter,
    SignerVerify, SigningCredentials,
};

#[test]
fn test_what_the_policy_denies_for_writing_is_refused() {
    set_policy("strict;deny:aes256@write".parse().expect("policy")).expect("set");
    let denied = |algorithm: &str| {
        format!(
            "Unsupported feature: the active crypto SecurityPolicy (mode=strict) denies \
             {algorithm} for write"
        )
    };

    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("the test certificate");
    let credentials = SigningCredentials::from_pkcs12(&p12, "testpass").expect("credentials");
    let sign = |digest_algorithm, sub_filter| {
        let options = SignOptions {
            digest_algorithm,
            sub_filter,
            ..Default::default()
        };
        PdfSigner::new(credentials.clone(), options).sign(b"signed")
    };
    let cms = sign(DigestAlgorithm::Sha256, SignatureSubFilter::Pkcs7Detached).expect("allowed");
    assert_eq!(verify_signer_detached(&cms, b"signed").unwrap(), SignerVerify::Valid);
    for (digest, sub_filter) in [
        (DigestAlgorithm::Sha1, SignatureSubFilter::Pkcs7Detached),
        (DigestAlgorithm::Sha256, SignatureSubFilter::Pkcs7Sha1),
        (DigestAlgorithm::Sha256, SignatureSubFilter::X509RsaSha1),
    ] {
        assert_eq!(sign(digest, sub_filter).unwrap_err().to_string(), denied("sha1"));
    }

    let config = EncryptionConfig::new("", "owner").with_algorithm(EncryptionAlgorithm::Aes256);
    let saved = DocumentEditor::from_bytes(one_page("BT ET"))
        .and_then(|mut e| e.save_to_bytes_with_options(SaveOptions::with_encryption(config)));
    assert_eq!(saved.unwrap_err().to_string(), denied("aes256"));
}
