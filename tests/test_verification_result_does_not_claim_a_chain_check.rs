//! A verification result says what was checked. The signer's certificate is
//! compared with the trusted roots, but no chain is built or validated, so the
//! result must not report a chain verdict, and must say so in its messages.
//! Signers using ECDSA are verified, so the documentation that said they were
//! not is backed by a test.

#![cfg(feature = "signatures")]

mod common;

use common::one_page;
use pdf_oxide::object::Object;
use pdf_oxide::signatures::{
    enumerate_signatures, sign_pdf_bytes, verify_signer, SignOptions, SignatureVerifier,
    SignerVerify, SigningCredentials, VerificationStatus,
};
use pdf_oxide::PdfDocument;
use std::collections::HashMap;

#[test]
fn test_a_verified_signature_does_not_report_the_chain_as_checked() {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    let credentials = SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12");
    let pdf = one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET");
    let signed = sign_pdf_bytes(&pdf, &credentials, SignOptions::default()).expect("sign");

    let doc = PdfDocument::from_bytes(signed.clone()).expect("reopen");
    let info = enumerate_signatures(&doc).expect("enumerate").remove(0);
    let contents = info.contents().expect("/Contents").to_vec();
    let mut d: HashMap<String, Object> = HashMap::new();
    d.insert("Type".into(), Object::Name("Sig".into()));
    d.insert("SubFilter".into(), Object::Name("adbe.pkcs7.detached".into()));
    d.insert(
        "ByteRange".into(),
        Object::Array(
            info.byte_range()
                .iter()
                .map(|i| Object::Integer(*i))
                .collect(),
        ),
    );
    d.insert("Contents".into(), Object::String(contents.clone()));

    let mut verifier = SignatureVerifier::new();
    verifier.add_trusted_root(credentials.certificate.clone());
    let result = verifier
        .verify(&signed, &Object::Dictionary(d), &contents)
        .expect("verify");

    assert_ne!(result.status, VerificationStatus::Invalid, "{result:?}");
    assert_eq!(result.chain_valid, None, "the chain was never evaluated");
    assert!(
        result
            .messages
            .iter()
            .any(|m| m.contains("chain was not validated")),
        "the result must say the chain was not checked: {:?}",
        result.messages
    );
}

/// Guard: the ECDSA verification the binding documentation describes.
#[test]
fn test_an_ecdsa_p256_signer_verifies() {
    let blob =
        std::fs::read("tests/fixtures/signatures/ecdsa_p256_sha256_detached.cms").expect("fixture");
    assert_eq!(verify_signer(&blob).expect("parse"), SignerVerify::Valid);
}

/// Guard: as above, for P-384 with SHA-384.
#[test]
fn test_an_ecdsa_p384_signer_verifies() {
    let blob =
        std::fs::read("tests/fixtures/signatures/ecdsa_p384_sha384_detached.cms").expect("fixture");
    assert_eq!(verify_signer(&blob).expect("parse"), SignerVerify::Valid);
}
