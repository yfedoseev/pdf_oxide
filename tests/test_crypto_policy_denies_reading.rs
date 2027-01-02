//! What a crypto policy denies for reading is refused where it is read: a
//! signature over that hash is not judged, a file under that cipher is not
//! opened. The policy is set once a process, so this binary has one test.
#![cfg(all(
    feature = "signatures",
    feature = "legacy-crypto",
    not(feature = "fips")
))]

mod common;

use common::one_page;
use pdf_oxide::crypto::set_policy;
use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::encryption::{
    CertSubFilter, CertificateEncryption, EncryptionHandler, RecipientInfo,
};
use pdf_oxide::signatures::{
    verify_signer, verify_signer_detached, verify_signer_encapsulated_sha1, DigestAlgorithm,
    PdfSigner, SignOptions, SignatureSubFilter, SignerVerify, SigningCredentials,
};
use pdf_oxide::PdfDocument;

#[test]
fn test_what_the_policy_denies_for_reading_is_refused() {
    let policy = "compat;deny:sha1@read;deny:rsa-pkcs1-sha384@read;deny:aes128@read";
    set_policy(policy.parse().expect("policy")).expect("set");
    let denied = |algorithm: &str| {
        format!(
            "Unsupported feature: the active crypto SecurityPolicy (mode=compat) denies \
             {algorithm} for read"
        )
    };

    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("the test certificate");
    let credentials = SigningCredentials::from_pkcs12(&p12, "testpass").expect("credentials");
    let signed = |digest_algorithm| {
        let options = SignOptions {
            digest_algorithm,
            ..Default::default()
        };
        PdfSigner::new(credentials.clone(), options)
            .sign(b"signed")
            .expect("writing is allowed")
    };
    let cms = signed(DigestAlgorithm::Sha256);
    assert_eq!(verify_signer_detached(&cms, b"signed").unwrap(), SignerVerify::Valid);
    for (digest, algorithm) in [
        (DigestAlgorithm::Sha1, "sha1"),
        (DigestAlgorithm::Sha384, "rsa-pkcs1-sha384"),
    ] {
        let cms = signed(digest);
        let said = denied(algorithm);
        assert_eq!(verify_signer(&cms).unwrap_err().to_string(), said);
        assert_eq!(
            verify_signer_detached(&cms, b"signed")
                .unwrap_err()
                .to_string(),
            said
        );
    }

    // A signature whose signed content is the SHA-1 of the file (§12.8.3.3.1),
    // itself digested with a hash that is allowed.
    let over_sha1 = PdfSigner::new(
        credentials.clone(),
        SignOptions {
            digest_algorithm: DigestAlgorithm::Sha256,
            sub_filter: SignatureSubFilter::Pkcs7Sha1,
            ..Default::default()
        },
    )
    .sign(b"signed")
    .expect("writing is allowed");
    assert_eq!(
        verify_signer_encapsulated_sha1(&over_sha1, b"signed")
            .unwrap_err()
            .to_string(),
        denied("sha1")
    );

    // The key of a file encrypted for a certificate is a SHA-1 (§7.6.4.3.2).
    let for_certificate = CertificateEncryption::new()
        .add_recipient(RecipientInfo::from_der(&credentials.certificate).expect("recipient"))
        .sub_filter(CertSubFilter::Pkcs7S4)
        .build()
        .expect("writing is allowed");
    let opened = EncryptionHandler::from_public_key(
        &for_certificate.encrypt_dict().to_object(),
        Vec::new(),
        &credentials.certificate,
        &credentials.private_key,
    );
    assert_eq!(opened.err().map(|e| e.to_string()), Some(denied("sha1")));

    let under = |algorithm| {
        let source = one_page("BT /F1 12 Tf 72 700 Td (Hello) Tj ET");
        let config = EncryptionConfig::new("", "owner").with_algorithm(algorithm);
        DocumentEditor::from_bytes(source)
            .and_then(|mut e| e.save_to_bytes_with_options(SaveOptions::with_encryption(config)))
            .expect("writing is allowed")
    };
    let text = |pdf| PdfDocument::from_bytes(pdf).and_then(|doc| doc.extract_text(0));
    assert_eq!(text(under(EncryptionAlgorithm::Aes256)).unwrap(), "Hello");
    assert_eq!(text(under(EncryptionAlgorithm::Rc4_128)).unwrap(), "Hello");
    let refused = text(under(EncryptionAlgorithm::Aes128)).unwrap_err();
    assert_eq!(refused.to_string(), denied("aes128"));
}
