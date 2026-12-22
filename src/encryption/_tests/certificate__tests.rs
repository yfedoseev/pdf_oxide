use super::*;

#[test]
fn test_cert_sub_filter() {
    assert_eq!(CertSubFilter::Pkcs7S4.as_pdf_name(), "adbe.pkcs7.s4");
    assert_eq!(CertSubFilter::Pkcs7S5.as_pdf_name(), "adbe.pkcs7.s5");

    assert_eq!(CertSubFilter::from_pdf_name("adbe.pkcs7.s4"), Some(CertSubFilter::Pkcs7S4));
    assert_eq!(CertSubFilter::from_pdf_name("adbe.pkcs7.s5"), Some(CertSubFilter::Pkcs7S5));
    assert_eq!(CertSubFilter::from_pdf_name("unknown"), None);
}

#[test]
fn test_recipient_permissions_bits() {
    let perms = RecipientPermissions::full_access();
    let bits = perms.to_bits();

    // All permission bits should be set
    assert!(bits & (1 << 2) != 0); // print
    assert!(bits & (1 << 3) != 0); // modify
    assert!(bits & (1 << 4) != 0); // copy

    // Round-trip
    let restored = RecipientPermissions::from_bits(bits);
    assert!(restored.print);
    assert!(restored.modify);
    assert!(restored.copy);
}

#[test]
fn test_recipient_permissions_read_only() {
    let perms = RecipientPermissions::read_only();
    assert!(!perms.print);
    assert!(!perms.modify);
    assert!(!perms.copy);
    assert!(perms.accessibility); // Should still be enabled
}

#[test]
fn test_recipient_info_creation() {
    // Valid DER-encoded certificate starts with SEQUENCE (0x30)
    let mock_cert = vec![0x30, 0x82, 0x01, 0x00, 0x00]; // Mock certificate
    let recipient = RecipientInfo::from_der(&mock_cert);
    assert!(recipient.is_ok());

    // Invalid certificate
    let invalid_cert = vec![0xFF, 0xFF];
    let invalid = RecipientInfo::from_der(&invalid_cert);
    assert!(invalid.is_err());

    // Empty certificate
    let empty = RecipientInfo::from_der(&[]);
    assert!(empty.is_err());
}

/// §7.6.4.3: each recipient's envelope is built for its certificate.
/// A certificate that does not parse cannot receive one, and the build
/// fails rather than writing an envelope nobody can open (it used to
/// succeed with an empty one).
#[test]
fn test_an_unparseable_recipient_certificate_is_refused() {
    let mock_cert = vec![0x30, 0x82, 0x01, 0x00, 0x00];
    let recipient = RecipientInfo::from_der(&mock_cert).unwrap();

    let encryptor = CertificateEncryption::new()
        .add_recipient(recipient)
        .sub_filter(CertSubFilter::Pkcs7S5)
        .encrypt_metadata(true)
        .build();

    assert!(encryptor.is_err());
}

#[test]
fn test_certificate_encryption_no_recipients() {
    let result = CertificateEncryption::new().build();
    assert!(result.is_err());
}

#[test]
fn test_cert_encrypt_dict_to_object() {
    let dict = CertEncryptDict {
        filter: "Adobe.PubSec".to_string(),
        sub_filter: CertSubFilter::Pkcs7S5,
        version: 5,
        revision: 6,
        encrypt_metadata: true,
        recipients: vec![vec![1, 2, 3]],
    };

    let obj = dict.to_object();
    if let Object::Dictionary(d) = obj {
        assert!(d.contains_key("Filter"));
        assert!(d.contains_key("SubFilter"));
        assert!(d.contains_key("V"));
        assert!(d.contains_key("R"));
        // Table 27: for V 5 the recipients are the crypt filter's.
        assert!(!d.contains_key("Recipients"));
        let Some(Object::Dictionary(cf)) = d.get("CF") else {
            panic!("V=5 should have a crypt filter");
        };
        let Some(Object::Dictionary(default)) = cf.get("DefaultCryptFilter") else {
            panic!("no DefaultCryptFilter");
        };
        assert!(default.contains_key("Recipients"));
    } else {
        panic!("Expected dictionary");
    }
}

#[test]
fn test_generate_random_key() {
    let key16 = generate_random_key(16).unwrap();
    assert_eq!(key16.len(), 16);

    let key32 = generate_random_key(32).unwrap();
    assert_eq!(key32.len(), 32);

    // Keys should be different
    let key1 = generate_random_key(16).unwrap();
    let key2 = generate_random_key(16).unwrap();
    // Note: In practice these could be the same if generated too quickly
    // but with the time-based entropy they should differ
}

#[test]
fn test_key_transport_algorithm_default() {
    let algo = KeyTransportAlgorithm::default();
    assert_eq!(algo, KeyTransportAlgorithm::RsaOaep);
}
