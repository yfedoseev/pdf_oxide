use super::*;

#[test]
fn test_digest_algorithm_names() {
    assert_eq!(DigestAlgorithm::Sha256.name(), "SHA-256");
    assert_eq!(DigestAlgorithm::Sha1.name(), "SHA-1");
}

#[test]
fn test_sub_filter_names() {
    assert_eq!(SignatureSubFilter::Pkcs7Detached.as_pdf_name(), "adbe.pkcs7.detached");
    assert_eq!(
        SignatureSubFilter::from_pdf_name("adbe.pkcs7.detached"),
        Some(SignatureSubFilter::Pkcs7Detached)
    );
}

#[test]
fn test_options_that_would_be_dropped_are_refused() {
    assert!(SignOptions::default().ensure_supported().is_ok());
    let timestamped = SignOptions::default().with_timestamp("http://tsa.invalid");
    assert!(matches!(timestamped.ensure_supported(), Err(Error::Unsupported(_))));
    let url_only = SignOptions {
        timestamp_url: Some("http://tsa.invalid".into()),
        ..Default::default()
    };
    assert!(matches!(url_only.ensure_supported(), Err(Error::Unsupported(_))));
    let visible = SignOptions::default().with_appearance(SignatureAppearance {
        page: 0,
        rect: Rect::new(0.0, 0.0, 100.0, 50.0),
        show_name: true,
        show_date: true,
        show_reason: false,
        show_location: false,
        background_image: None,
        font_size: 10.0,
    });
    assert!(matches!(visible.ensure_supported(), Err(Error::Unsupported(_))));
}

#[test]
fn test_a_default_result_does_not_claim_the_chain_was_checked() {
    let r = VerificationResult::default();
    assert_eq!(r.chain_valid, None);
    assert_eq!(r.timestamp_valid, None);
}

#[test]
fn test_sign_options_default() {
    let opts = SignOptions::default();
    assert_eq!(opts.digest_algorithm, DigestAlgorithm::Sha256);
    assert_eq!(opts.sub_filter, SignatureSubFilter::Pkcs7Detached);
    assert!(!opts.embed_timestamp);
}

#[test]
fn test_sign_options_builder() {
    let opts = SignOptions::default()
        .with_reason("Test signing")
        .with_location("Test City");
    assert_eq!(opts.reason, Some("Test signing".to_string()));
    assert_eq!(opts.location, Some("Test City".to_string()));
}

#[test]
fn test_verification_status() {
    assert!(VerificationStatus::Valid.is_valid());
    assert!(!VerificationStatus::Invalid.is_valid());
    assert!(VerificationStatus::ValidWithWarnings.is_ok());
    assert!(!VerificationStatus::Unknown.is_valid());
}

#[test]
fn test_signing_credentials_debug() {
    let creds = SigningCredentials::new(vec![1, 2, 3], vec![4, 5, 6]);
    let debug = format!("{:?}", creds);
    assert!(debug.contains("[REDACTED]"));
    assert!(debug.contains("3 bytes"));
}

#[test]
#[cfg(feature = "signatures")]
fn test_from_pem_loads_cert_and_key() {
    let cert_pem = std::fs::read_to_string("tests/fixtures/test_signing_cert.pem")
        .expect("test fixture must exist");
    let key_pem = std::fs::read_to_string("tests/fixtures/test_signing_key.pem")
        .expect("test fixture must exist");
    let creds = SigningCredentials::from_pem(&cert_pem, &key_pem).expect("from_pem should succeed");
    assert!(!creds.certificate.is_empty(), "certificate must be non-empty");
    assert!(!creds.private_key.is_empty(), "private key must be non-empty");
    let subj = creds.subject().expect("subject must parse");
    assert!(subj.contains("pdfoxide-test"), "subject must include CN: got {subj}");
}

#[test]
#[cfg(feature = "signatures")]
fn test_from_pem_rejects_invalid_cert() {
    let result = SigningCredentials::from_pem("not a pem at all", "also bad");
    assert!(result.is_err(), "should reject invalid PEM cert");
}

#[test]
#[cfg(feature = "signatures")]
fn test_from_pkcs12_loads_cert_and_key() {
    let data = std::fs::read("tests/fixtures/test_signing.p12").expect("test fixture must exist");
    let creds = SigningCredentials::from_pkcs12(&data, "testpass")
        .expect("from_pkcs12 should succeed with correct password");
    assert!(!creds.certificate.is_empty(), "certificate must be non-empty");
    assert!(!creds.private_key.is_empty(), "private key must be non-empty");
    let subj = creds.subject().expect("subject must parse");
    assert!(subj.contains("pdfoxide-test"), "subject must include CN: got {subj}");
}

#[test]
#[cfg(feature = "signatures")]
fn test_from_pkcs12_rejects_wrong_password() {
    let data = std::fs::read("tests/fixtures/test_signing.p12").expect("test fixture must exist");
    // Wrong password leads to either parse error or empty key/cert bags.
    // Either outcome is acceptable — we just must not panic.
    let result = SigningCredentials::from_pkcs12(&data, "wrongpassword");
    // The p12 crate may or may not fail at parse time; it may return Ok
    // but with empty bags — treat both as "not usable".
    match result {
        Err(_) => { /* correct: explicit parse error */ },
        Ok(c) => {
            // p12 decryption with wrong password silently gives garbage
            // bytes; the cert DER will fail to parse as X.509.
            assert!(
                c.subject().is_err() || c.certificate.is_empty() || c.private_key.is_empty(),
                "wrong-password PKCS#12 must not yield valid usable credentials"
            );
        },
    }
}

#[test]
#[cfg(feature = "signatures")]
fn test_from_pkcs12_rejects_garbage() {
    let result = SigningCredentials::from_pkcs12(b"not pkcs12 data", "password");
    assert!(result.is_err(), "should reject non-PKCS#12 data");
}
