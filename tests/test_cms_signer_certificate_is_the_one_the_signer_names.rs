//! The signer's certificate is the one the SignerInfo identifies.
//!
//! RFC 5652 §5.3 names the signer's certificate through the SignerInfo's
//! `sid` — issuer and serial number, or subject key identifier — and makes
//! `certificates` a SET, which DER encodes in sorted order, not signer-first.
//! `extract_signer_certificate_der` returned the first certificate in the set,
//! and `find_signer_certificate` returned the first one for any
//! subject-key-identifier `sid`, so a chain whose intermediate encodes before
//! the leaf reported (and verified against) the intermediate.
//!
//! The decoy is an unrelated self-signed certificate that encodes ahead of the
//! signer's, so it sorts first in the set.

#![cfg(feature = "signatures")]

use cms::cert::x509::Certificate;
use cms::cert::{CertificateChoices, IssuerAndSerialNumber};
use cms::content_info::ContentInfo;
use cms::signed_data::{CertificateSet, SignedData, SignerIdentifier};
use der::{Decode, Encode};
use pdf_oxide::signatures::{
    extract_signer_certificate_der, verify_signer_detached, PdfSigner, SignOptions, SignerVerify,
    SigningCredentials,
};

const CONTENT: &[u8] = b"the signed byte ranges";

/// An unrelated self-signed P-256 certificate, 376 bytes, generated with
///
///     openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 \
///       -nodes -days 3650 -subj '/CN=decoy' -outform DER
///
/// Shorter than the RSA signer's, so its DER sorts ahead of it in a SET.
fn decoy_certificate_der() -> Vec<u8> {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD
        .decode(concat!(
            "MIIBdDCCARugAwIBAgIUWjef8dwscZdu4ZFaR2Zl2AAXabowCgYIKoZIzj0E",
            "AwIwEDEOMAwGA1UEAwwFZGVjb3kwHhcNMjYwOTIyMjEzOTA4WhcNMzYwOTE5",
            "MjEzOTA4WjAQMQ4wDAYDVQQDDAVkZWNveTBZMBMGByqGSM49AgEGCCqGSM49",
            "AwEHA0IABIJccirkmkBggKHoZEX4w90RyGxsHUG76CyXeq+tFMi+XQAv3Nc3",
            "srTfcU1b9gDq+4jf9LTVjwqbTMR2SMl2dL6jUzBRMB0GA1UdDgQWBBRe/foY",
            "w84ql8KtD/o3nXIXhyK7qDAfBgNVHSMEGDAWgBRe/foYw84ql8KtD/o3nXIX",
            "hyK7qDAPBgNVHRMBAf8EBTADAQH/MAoGCCqGSM49BAMCA0cAMEQCIAXe0sOr",
            "N/9WsnynZqhyduSjWAhCnhEzP0QDWoigq12oAiBPv4wUD3Ymlgwp8AyuPscJ",
            "rIhHhZc1bSjPYdbPw9/jwA==",
        ))
        .expect("valid base64")
}

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
}

/// A CMS signed by the fixture credentials, with a decoy certificate added
/// that sorts ahead of the signer's, and the signer identified by `sid`.
fn cms_with_decoy(sid: impl FnOnce(&Certificate) -> SignerIdentifier) -> (Vec<u8>, Vec<u8>) {
    let creds = credentials();
    let signer_der = creds.certificate.clone();
    let cms = PdfSigner::new(creds, SignOptions::default())
        .sign(CONTENT)
        .expect("sign");

    let ci = ContentInfo::from_der(&cms).expect("ContentInfo");
    let mut sd = SignedData::from_der(&ci.content.to_der().unwrap()).expect("SignedData");
    let signer = Certificate::from_der(&signer_der).expect("cert");
    let decoy_der = decoy_certificate_der();
    let decoy = Certificate::from_der(&decoy_der).expect("decoy");
    assert!(decoy_der < signer_der, "the decoy must encode ahead of the signer");

    let set = CertificateSet(
        vec![
            CertificateChoices::Certificate(decoy),
            CertificateChoices::Certificate(signer.clone()),
        ]
        .try_into()
        .unwrap(),
    );
    sd.certificates = Some(set);
    let mut infos: Vec<_> = sd.signer_infos.0.iter().cloned().collect();
    infos[0].sid = sid(&signer);
    sd.signer_infos = cms::signed_data::SignerInfos(infos.try_into().unwrap());

    let first = match sd.certificates.as_ref().unwrap().0.iter().next().unwrap() {
        CertificateChoices::Certificate(c) => c.to_der().unwrap(),
        _ => unreachable!(),
    };
    assert_eq!(first, decoy_der, "the decoy must be first in the SET");

    let content = der::Any::encode_from(&sd).unwrap();
    let rebuilt = ContentInfo {
        content_type: ci.content_type,
        content,
    }
    .to_der()
    .unwrap();
    (rebuilt, signer_der)
}

fn by_issuer_and_serial(c: &Certificate) -> SignerIdentifier {
    SignerIdentifier::IssuerAndSerialNumber(IssuerAndSerialNumber {
        issuer: c.tbs_certificate().issuer().clone(),
        serial_number: c.tbs_certificate().serial_number().clone(),
    })
}

#[test]
fn test_extracted_signer_certificate_is_the_one_the_sid_names() {
    let (cms, signer_der) = cms_with_decoy(by_issuer_and_serial);
    assert_eq!(extract_signer_certificate_der(&cms).expect("extract"), signer_der);
}

#[test]
fn test_verification_uses_the_certificate_the_sid_names() {
    let (cms, _) = cms_with_decoy(by_issuer_and_serial);
    assert!(matches!(verify_signer_detached(&cms, CONTENT).unwrap(), SignerVerify::Valid));
}

fn by_subject_key_identifier(c: &Certificate) -> SignerIdentifier {
    use cms::cert::x509::ext::pkix::SubjectKeyIdentifier;
    let (_, ski) = c
        .tbs_certificate()
        .get_extension::<SubjectKeyIdentifier>()
        .expect("extensions parse")
        .expect("the fixture certificate carries a subject key identifier");
    SignerIdentifier::SubjectKeyIdentifier(ski)
}

#[test]
fn test_verification_finds_the_signer_by_subject_key_identifier() {
    let (cms, _) = cms_with_decoy(by_subject_key_identifier);
    assert!(matches!(verify_signer_detached(&cms, CONTENT).unwrap(), SignerVerify::Valid));
}

#[test]
fn test_extraction_finds_the_signer_by_subject_key_identifier() {
    let (cms, signer_der) = cms_with_decoy(by_subject_key_identifier);
    assert_eq!(extract_signer_certificate_der(&cms).expect("extract"), signer_der);
}
