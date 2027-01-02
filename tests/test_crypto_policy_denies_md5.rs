//! A policy that denies MD5 denies every file whose keys are made with it, whatever
//! revision the file states. The policy is set once a process, so this binary has one test.
#![cfg(all(
    feature = "signatures",
    feature = "legacy-crypto",
    not(feature = "fips")
))]

use pdf_oxide::crypto::{inventory, set_policy, AlgorithmId};
use pdf_oxide::encryption::{
    CertSubFilter, CertificateEncryption, EncryptionHandler, RecipientInfo,
};
use pdf_oxide::object::Object;
use pdf_oxide::signatures::SigningCredentials;

/// An `/Encrypt` dictionary of the standard security handler.
fn standard(version: i64, revision: i64) -> Object {
    let length = if revision >= 5 { 48 } else { 32 };
    let entries = [
        ("Filter", Object::Name("Standard".to_string())),
        ("V", Object::Integer(version)),
        ("R", Object::Integer(revision)),
        ("P", Object::Integer(-4)),
        ("O", Object::String(vec![0; length])),
        ("U", Object::String(vec![0; length])),
        ("OE", Object::String(vec![0; 32])),
        ("UE", Object::String(vec![0; 32])),
    ];
    Object::Dictionary(
        entries
            .into_iter()
            .map(|(key, value)| (key.to_string(), value))
            .collect(),
    )
}

#[test]
fn test_a_file_whose_keys_need_md5_is_refused_whatever_its_revision() {
    set_policy("compat;deny:md5@read".parse().expect("policy")).expect("set");
    let refused = |version, revision| {
        EncryptionHandler::new(&standard(version, revision), Vec::new())
            .err()
            .map(|e| e.to_string())
    };
    assert_eq!(refused(5, 6), None);
    assert!(!inventory().contains(&AlgorithmId::HashMd5));

    // §7.6.2, Algorithm 1: the key of each object is an MD5 in versions 1 to 4. A negative
    // revision is read as a large one.
    for (version, revision, shown) in [
        (4, 4, 4),
        (4, 6, 6),
        (2, 5, 5),
        (1, 6, 6),
        (4, -1, u32::MAX),
    ] {
        let expected = format!(
            "Invalid PDF: active crypto SecurityPolicy (mode=compat) forbids opening PDF \
             Standard Security V={version} R={shown} (its keys are made with MD5, denied for \
             read). Set a 'compat' crypto policy to read legacy-encrypted documents."
        );
        assert_eq!(refused(version, revision), Some(expected));
    }
    assert!(inventory().contains(&AlgorithmId::HashMd5));

    // A 128-bit file encrypted for a certificate makes them the same way.
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("the test certificate");
    let credentials = SigningCredentials::from_pkcs12(&p12, "testpass").expect("credentials");
    let opened = |sub_filter| {
        let encryption = CertificateEncryption::new()
            .add_recipient(RecipientInfo::from_der(&credentials.certificate).expect("recipient"))
            .sub_filter(sub_filter)
            .build()
            .expect("writing is allowed");
        EncryptionHandler::from_public_key(
            &encryption.encrypt_dict().to_object(),
            Vec::new(),
            &credentials.certificate,
            &credentials.private_key,
        )
        .err()
        .map(|e| e.to_string())
    };
    let denied = "Invalid PDF: active crypto SecurityPolicy (mode=compat) forbids opening PDF \
                  public-key security V=4 (its keys are made with MD5, denied for read). Set a \
                  'compat' crypto policy to read legacy-encrypted documents.";
    assert_eq!(opened(CertSubFilter::Pkcs7S4), Some(denied.to_string()));
    assert_eq!(opened(CertSubFilter::Pkcs7S5), None);
}
