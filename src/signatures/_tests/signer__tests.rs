use super::*;

#[test]
fn test_pdf_text_hex_is_a_text_string_not_raw_utf8() {
    // PDFDocEncoding: 'ó' is the single byte F3.
    assert_eq!(
        pdf_text_hex("Aprovado Lógico"),
        "<41 70 72 6F 76 61 64 6F 20 4C F3 67 69 63 6F>".replace(' ', "")
    );
    // UTF-16BE behind its byte-order mark.
    assert_eq!(pdf_text_hex("東京"), "<FEFF67714EAC>");
    assert_eq!(pdf_text_hex(""), "<>");
}

#[test]
fn test_format_pdf_date() {
    let date = crate::pdf_date::format_pdf_date_utc();
    assert!(date.starts_with("D:"));
    assert!(date.ends_with("Z"));
}

#[test]
fn test_signer_placeholder() {
    let creds = SigningCredentials::new(vec![], vec![]);
    let opts = SignOptions {
        estimated_size: 1024,
        ..Default::default()
    };
    let signer = PdfSigner::new(creds, opts);

    let placeholder = signer.generate_contents_placeholder();
    // 1024 * 2 + 2 = 2050 characters
    assert_eq!(placeholder.len(), 2050);
    assert!(placeholder.starts_with('<'));
    assert!(placeholder.ends_with('>'));
}

#[test]
fn test_a_signing_time_without_a_pdf_date_is_an_error_not_1970() {
    for t in [-1, 253_402_300_800] {
        let signer = PdfSigner::new(
            SigningCredentials::new(vec![], vec![]),
            SignOptions::default().with_signing_time(t),
        );
        assert!(signer.build_signature_dictionary().is_err(), "time {t}");
    }
}

#[test]
fn test_build_signature_dictionary() {
    let creds = SigningCredentials::new(vec![], vec![]);
    let opts = SignOptions {
        reason: Some("Test signing".to_string()),
        location: Some("Test City".to_string()),
        ..Default::default()
    };
    let signer = PdfSigner::new(creds, opts);

    let dict = signer.build_signature_dictionary().unwrap();
    assert!(dict.contains("/Type /Sig"));
    assert!(dict.contains("/Filter /Adobe.PPKLite"));
    assert!(dict.contains("/SubFilter /adbe.pkcs7.detached"));
    assert!(dict.contains(&format!("/Reason {}", pdf_text_hex("Test signing"))));
    assert!(dict.contains(&format!("/Location {}", pdf_text_hex("Test City"))));
    assert!(dict.contains("/ByteRange"));
    assert!(dict.contains("/M (D:"));
}

#[test]
fn test_calculate_byte_range() {
    let creds = SigningCredentials::new(vec![], vec![]);
    let opts = SignOptions {
        estimated_size: 50, // 50 bytes = 102 char placeholder
        ..Default::default()
    };
    let signer = PdfSigner::new(creds, opts);

    let byte_range = signer.calculate_byte_range(1000, 400);
    assert_eq!(byte_range[0], 0);
    assert_eq!(byte_range[1], 400);
    assert_eq!(byte_range[2], 502); // 400 + 102
    assert_eq!(byte_range[3], 498); // 1000 - 502
}

#[test]
#[cfg(feature = "signatures")]
fn test_sign_produces_valid_cms_blob() {
    use super::super::cms_verify::SignerVerify;
    use super::super::types::SignOptions;
    use super::super::{verify_signer_detached, SigningCredentials};

    let cert_pem = std::fs::read_to_string("tests/fixtures/test_signing_cert.pem")
        .expect("test fixture must exist");
    let key_pem = std::fs::read_to_string("tests/fixtures/test_signing_key.pem")
        .expect("test fixture must exist");
    let creds = SigningCredentials::from_pem(&cert_pem, &key_pem).expect("credentials must load");

    let content = b"hello world this is the signed PDF content";
    let signer = PdfSigner::new(creds, SignOptions::default());
    let cms_blob = signer.sign(content).expect("sign must succeed");

    // The produced blob must be parseable and verifiable
    let result =
        verify_signer_detached(&cms_blob, content).expect("verify_signer_detached must not error");
    assert_eq!(
        result,
        SignerVerify::Valid,
        "signature must verify as Valid with the same content"
    );
}

#[test]
#[cfg(feature = "signatures")]
fn test_sign_pades_adds_ess_and_still_verifies() {
    use super::super::cms_verify::SignerVerify;
    use super::super::types::SignOptions;
    use super::super::{verify_signer_detached, SigningCredentials};

    let cert_pem = std::fs::read_to_string("tests/fixtures/test_signing_cert.pem").unwrap();
    let key_pem = std::fs::read_to_string("tests/fixtures/test_signing_key.pem").unwrap();
    let creds = SigningCredentials::from_pem(&cert_pem, &key_pem).unwrap();
    let content = b"PAdES-B-B content under signature";
    let signer = PdfSigner::new(creds, SignOptions::default());

    // id-aa-signingCertificateV2 OID content octets.
    const ESS_OID: &[u8] = &[
        0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x09, 0x10, 0x02, 0x2F,
    ];

    // Legacy path: still Valid, and carries NO ESS attribute
    // (byte-compat for existing adbe.pkcs7.detached users).
    let legacy = signer.sign(content).unwrap();
    assert_eq!(verify_signer_detached(&legacy, content).unwrap(), SignerVerify::Valid);
    assert!(
        !legacy.windows(ESS_OID.len()).any(|w| w == ESS_OID),
        "legacy sign() must not add the ESS attribute"
    );

    // PAdES path: the ESS signing-certificate-v2 attr is present AND
    // the signature still verifies (the signed-attrs hash + RSA sign
    // correctly account for the extra signed attribute — the core
    // correctness check, short of the EU-DSS validator).
    let pades = signer.sign_pades(content).unwrap();
    assert!(
        pades.windows(ESS_OID.len()).any(|w| w == ESS_OID),
        "sign_pades() must embed the ESS signing-certificate-v2 attr"
    );
    assert_eq!(
        verify_signer_detached(&pades, content).unwrap(),
        SignerVerify::Valid,
        "PAdES signature with ESS must still verify as Valid"
    );
    // Tampered content must fail for the PAdES blob too.
    assert_ne!(
        verify_signer_detached(&pades, b"different content").unwrap(),
        SignerVerify::Valid
    );
}

#[test]
#[cfg(feature = "signatures")]
fn test_sign_pades_t_embeds_timestamp_and_classifies_bt() {
    use super::super::cms_verify::SignerVerify;
    use super::super::types::{SignOptions, SignatureInfo};
    use super::super::{classify_pades_level, verify_signer_detached, SigningCredentials};
    use crate::signatures::PadesLevel;

    let cert_pem = std::fs::read_to_string("tests/fixtures/test_signing_cert.pem").unwrap();
    let key_pem = std::fs::read_to_string("tests/fixtures/test_signing_key.pem").unwrap();
    let creds = SigningCredentials::from_pem(&cert_pem, &key_pem).unwrap();
    let content = b"PAdES-B-T content under signature";
    let signer = PdfSigner::new(creds, SignOptions::default());

    // A throwaway TSA with the test key (no network in unit tests). It must
    // receive the signature value to timestamp.
    let tsa = SigningCredentials::from_pem(&cert_pem, &key_pem).unwrap();
    let seen = std::cell::RefCell::new(Vec::new());
    let token: &dyn Fn(&[u8]) -> Result<Vec<u8>> = &|sig: &[u8]| {
        *seen.borrow_mut() = sig.to_vec();
        Ok(super::super::timestamp::token_builder::signed_token(
            &tsa.certificate,
            &tsa.private_key,
            super::super::timestamp::token_builder::OID_CT_TSTINFO,
            &super::super::timestamp::token_builder::tst_info(
                super::super::timestamp::token_builder::ImprintHash::Sha256,
                sig,
            ),
        ))
    };

    let b_b = signer.sign_pades(content).unwrap();
    let b_t = signer.sign_pades_t(content, token).unwrap();

    // The timestamper was invoked over the (non-empty) signature value.
    assert!(!seen.borrow().is_empty(), "timestamper must see the sig value");

    // I7: B-T does not change the signed bytes — the RSA signature
    // value is deterministic and identical to the B-B form (only an
    // UNSIGNED attribute was added). The 256-byte sig appears in both.
    let sig = &seen.borrow().clone();
    assert!(b_b.windows(sig.len()).any(|w| w == sig.as_slice()));
    assert!(b_t.windows(sig.len()).any(|w| w == sig.as_slice()));

    // The B-T CMS still verifies (unsigned attr is outside the
    // signed data).
    assert_eq!(verify_signer_detached(&b_t, content).unwrap(), SignerVerify::Valid);

    // id-aa-signatureTimeStampToken OID present, and the real cms
    // decoder (via classify) sees it as an unsigned attr ⇒ B-T.
    const TS_OID: &[u8] = &[
        0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x09, 0x10, 0x02, 0x0E,
    ];
    assert!(b_t.windows(TS_OID.len()).any(|w| w == TS_OID));
    let info = SignatureInfo {
        signer_name: None,
        signing_time: None,
        reason: None,
        location: None,
        contact_info: None,
        sub_filter: None,
        covers_whole_document: false,
        byte_range: vec![],
        certificate_cn: None,
        certificate_issuer: None,
        valid_from: None,
        valid_to: None,
        contents: Some(b_t.clone()),
        ..Default::default()
    };
    assert_eq!(classify_pades_level(&info, None), PadesLevel::BT);
    // The plain B-B blob (no ts attr) classifies as BB.
    let info_bb = SignatureInfo {
        contents: Some(b_b),
        ..info
    };
    assert_eq!(classify_pades_level(&info_bb, None), PadesLevel::BB);
}

#[test]
#[cfg(feature = "signatures")]
fn test_sign_detects_tampered_content() {
    use super::super::cms_verify::SignerVerify;
    use super::super::types::SignOptions;
    use super::super::{verify_signer_detached, SigningCredentials};

    let cert_pem = std::fs::read_to_string("tests/fixtures/test_signing_cert.pem")
        .expect("test fixture must exist");
    let key_pem = std::fs::read_to_string("tests/fixtures/test_signing_key.pem")
        .expect("test fixture must exist");
    let creds = SigningCredentials::from_pem(&cert_pem, &key_pem).expect("credentials must load");

    let content = b"original content";
    let tampered = b"tampered content!";
    let signer = PdfSigner::new(creds, SignOptions::default());
    let cms_blob = signer.sign(content).expect("sign must succeed");

    let result = verify_signer_detached(&cms_blob, tampered)
        .expect("verify must not error on tampered content");
    assert_eq!(result, SignerVerify::Invalid, "tampered content must verify as Invalid");
}

#[test]
#[cfg(feature = "signatures")]
fn test_sign_via_pkcs12() {
    use super::super::cms_verify::SignerVerify;
    use super::super::types::SignOptions;
    use super::super::{verify_signer_detached, SigningCredentials};

    let p12_data =
        std::fs::read("tests/fixtures/test_signing.p12").expect("test fixture must exist");
    let creds = SigningCredentials::from_pkcs12(&p12_data, "testpass").expect("PKCS#12 must load");

    let content = b"PDF content for pkcs12 signing test";
    let signer = PdfSigner::new(creds, SignOptions::default());
    let cms_blob = signer.sign(content).expect("sign must succeed");

    let result = verify_signer_detached(&cms_blob, content).expect("verify must not error");
    assert_eq!(result, SignerVerify::Valid, "PKCS#12-signed blob must verify as Valid");
}

/// One signature per SubFilter of Table 252, each verified the way that
/// SubFilter defines, and each refused for other content.
#[test]
#[cfg(feature = "signatures")]
fn test_each_sub_filter_signs_and_verifies_its_own_form() {
    use super::super::cms_verify::{
        verify_signer_encapsulated_sha1, verify_x509_rsa_sha1, SignerVerify,
    };
    use super::super::types::SignOptions;
    use super::super::SigningCredentials;

    let p12_data =
        std::fs::read("tests/fixtures/test_signing.p12").expect("test fixture must exist");
    let creds = SigningCredentials::from_pkcs12(&p12_data, "testpass").expect("PKCS#12 must load");
    let content = b"signed bytes of a revision";
    let tampered = b"signed bytes of a revisioN";
    let signer = |sub_filter| {
        PdfSigner::new(
            creds.clone(),
            SignOptions {
                sub_filter,
                ..Default::default()
            },
        )
    };

    // §12.8.3.3.1: the SHA-1 digest of the content, encapsulated.
    let pkcs7_sha1 = signer(SignatureSubFilter::Pkcs7Sha1).sign(content).unwrap();
    assert_eq!(
        verify_signer_encapsulated_sha1(&pkcs7_sha1, content).unwrap(),
        SignerVerify::Valid
    );
    assert_eq!(
        verify_signer_encapsulated_sha1(&pkcs7_sha1, tampered).unwrap(),
        SignerVerify::Invalid
    );

    // A PKCS#1 signature in an OCTET STRING, checked against /Cert.
    let x509 = signer(SignatureSubFilter::X509RsaSha1)
        .sign(content)
        .unwrap();
    assert_eq!(x509[0], 0x04, "an OCTET STRING");
    assert_eq!(
        verify_x509_rsa_sha1(&x509, &creds.certificate, content).unwrap(),
        SignerVerify::Valid
    );
    assert_eq!(
        verify_x509_rsa_sha1(&x509, &creds.certificate, tampered).unwrap(),
        SignerVerify::Invalid
    );
    let dict = signer(SignatureSubFilter::X509RsaSha1)
        .build_signature_dictionary()
        .unwrap();
    assert!(dict.contains("/Cert <"), "{dict}");
}
