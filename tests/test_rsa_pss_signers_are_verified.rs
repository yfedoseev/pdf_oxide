//! A CMS signer that signs with RSA-PSS is verified, not reported as unsupported,
//! for each digest the library maps; a tampered signature is invalid. A signature
//! made with other PSS parameters than the verifier checks (a salt of another
//! length) is unknown, never reported as tampered.

#![cfg(feature = "signatures")]

use pdf_oxide::signatures::{verify_signer, verify_signer_detached, SignerVerify};

fn verdict(name: &str) -> SignerVerify {
    let blob = std::fs::read(format!("tests/fixtures/signatures/{name}.cms")).expect("fixture");
    verify_signer(&blob).expect("the blob parses")
}

#[test]
fn test_an_rsa_pss_sha256_signer_verifies() {
    assert_eq!(verdict("rsa_pss_sha256_detached"), SignerVerify::Valid);
}

#[test]
fn test_an_rsa_pss_sha384_signer_verifies() {
    assert_eq!(verdict("rsa_pss_sha384_detached"), SignerVerify::Valid);
}

#[test]
fn test_an_rsa_pss_sha512_signer_verifies() {
    assert_eq!(verdict("rsa_pss_sha512_detached"), SignerVerify::Valid);
}

#[test]
fn test_a_tampered_rsa_pss_signature_is_invalid() {
    assert_eq!(verdict("rsa_pss_sha256_detached_tampered"), SignerVerify::Invalid);
}

#[test]
fn test_an_rsa_pss_signature_with_another_salt_length_is_unknown_not_invalid() {
    // A valid signature (salt of 20 bytes under SHA-256) that the digest-length
    // salt check cannot confirm; calling it Invalid would call it tampered.
    assert_eq!(verdict("rsa_pss_sha256_salt20_detached"), SignerVerify::Unknown);
}

fn detached(content: &[u8]) -> SignerVerify {
    let blob =
        std::fs::read("tests/fixtures/signatures/rsa_pss_sha256_detached.cms").expect("fixture");
    verify_signer_detached(&blob, content).expect("the blob parses")
}

#[test]
fn test_an_rsa_pss_signature_verifies_end_to_end_against_its_content() {
    let content =
        std::fs::read("tests/fixtures/signatures/rsa_pss_detached_content.bin").expect("fixture");
    assert_eq!(detached(&content), SignerVerify::Valid);
}

#[test]
fn test_an_rsa_pss_signature_over_other_content_is_invalid() {
    assert_eq!(detached(b"other content"), SignerVerify::Invalid);
}
