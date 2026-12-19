//! A CMS signer is verified for every pairing of a P-256 or P-384 key with
//! SHA-256, SHA-384 or SHA-512, not only the curve's own hash.

#![cfg(feature = "signatures")]

use pdf_oxide::signatures::{verify_signer, SignerVerify};

fn verdict(name: &str) -> SignerVerify {
    let blob = std::fs::read(format!("tests/fixtures/signatures/{name}.cms")).expect("fixture");
    verify_signer(&blob).expect("the blob parses")
}

#[test]
fn test_a_p256_key_with_sha256_still_verifies() {
    assert_eq!(verdict("ecdsa_p256_sha256_detached"), SignerVerify::Valid);
}

#[test]
fn test_a_p384_key_with_sha384_still_verifies() {
    assert_eq!(verdict("ecdsa_p384_sha384_detached"), SignerVerify::Valid);
}

#[test]
fn test_a_p256_key_with_sha384_verifies() {
    assert_eq!(verdict("ecdsa_p256_sha384_detached"), SignerVerify::Valid);
}

#[test]
fn test_a_p256_key_with_sha512_verifies() {
    assert_eq!(verdict("ecdsa_p256_sha512_detached"), SignerVerify::Valid);
}

#[test]
fn test_a_p384_key_with_sha256_verifies() {
    assert_eq!(verdict("ecdsa_p384_sha256_detached"), SignerVerify::Valid);
}

#[test]
fn test_a_p384_key_with_sha512_verifies() {
    assert_eq!(verdict("ecdsa_p384_sha512_detached"), SignerVerify::Valid);
}

#[test]
fn test_a_tampered_signature_is_invalid_not_unknown() {
    assert_eq!(verdict("ecdsa_p256_sha512_detached_tampered"), SignerVerify::Invalid);
    assert_eq!(verdict("ecdsa_p384_sha256_detached_tampered"), SignerVerify::Invalid);
}

#[test]
fn test_a_p521_key_is_unknown_not_invalid() {
    // A curve the verifier does not apply is not judged: calling the signature
    // invalid would call it tampered.
    assert_eq!(verdict("ecdsa_p521_sha512_detached"), SignerVerify::Unknown);
}
