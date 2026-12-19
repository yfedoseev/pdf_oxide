//! A signature dictionary's `/Name`, `/Reason`, `/Location` and `/ContactInfo`
//! are text strings (ISO 32000-1:2008 Table 252, §7.9.2.2): PDFDocEncoding, or
//! UTF-16BE behind the byte-order mark `FE FF`. They read back as the strings
//! that were signed with, whatever the script.

#![cfg(feature = "signatures")]

mod common;

use common::one_page;
use pdf_oxide::object::Object;
use pdf_oxide::signatures::{
    enumerate_signatures, sign_pdf_bytes, SignOptions, SignatureVerifier, SigningCredentials,
};
use pdf_oxide::PdfDocument;
use std::collections::HashMap;

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
}

#[test]
fn test_non_ascii_signature_text_entries_read_back_exactly() {
    let options = SignOptions {
        name: Some("José".into()),
        reason: Some("Aprovado Lógico".into()),
        location: Some("東京".into()),
        contact_info: Some("Zoë ‑ 日本".into()),
        ..Default::default()
    };
    let signed =
        sign_pdf_bytes(&one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET"), &credentials(), options)
            .expect("sign");
    let doc = PdfDocument::from_bytes(signed).expect("reopen");
    let sigs = enumerate_signatures(&doc).expect("enumerate");
    assert_eq!(sigs.len(), 1);
    let info = &sigs[0];
    assert_eq!(info.signer_name.as_deref(), Some("José"));
    assert_eq!(info.reason.as_deref(), Some("Aprovado Lógico"));
    assert_eq!(info.location.as_deref(), Some("東京"));
    assert_eq!(info.contact_info.as_deref(), Some("Zoë ‑ 日本"));
}

/// Guard: ASCII entries, as written before, read back unchanged.
#[test]
fn test_ascii_signature_text_entries_still_read_back() {
    let options = SignOptions {
        name: Some("Ada".into()),
        reason: Some("Approved".into()),
        location: Some("HQ".into()),
        contact_info: Some("ada@example.com".into()),
        ..Default::default()
    };
    let signed =
        sign_pdf_bytes(&one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET"), &credentials(), options)
            .expect("sign");
    let doc = PdfDocument::from_bytes(signed).expect("reopen");
    let info = enumerate_signatures(&doc).expect("enumerate").remove(0);
    assert_eq!(info.signer_name.as_deref(), Some("Ada"));
    assert_eq!(info.reason.as_deref(), Some("Approved"));
    assert_eq!(info.location.as_deref(), Some("HQ"));
    assert_eq!(info.contact_info.as_deref(), Some("ada@example.com"));
}

fn extract(entries: &[(&str, &[u8])]) -> pdf_oxide::signatures::SignatureInfo {
    let mut dict: HashMap<String, Object> = HashMap::new();
    for (k, v) in entries {
        dict.insert((*k).to_string(), Object::String(v.to_vec()));
    }
    SignatureVerifier::new()
        .extract_signature_info(&Object::Dictionary(dict))
        .expect("extract")
}

/// The extractor decodes text strings: UTF-16BE behind its mark, and a lone
/// byte as PDFDocEncoding rather than as (invalid) UTF-8.
#[test]
fn test_extractor_decodes_utf16_and_pdfdoc_text_strings() {
    let info = extract(&[
        ("Name", &[0xFE, 0xFF, 0x00, 0x41, 0x00, 0xE9]),
        ("Reason", &[0xE9]),
        ("Location", &[0xFE, 0xFF, 0x65, 0xE5, 0x67, 0x2C]),
        ("ContactInfo", b"plain"),
    ]);
    assert_eq!(info.signer_name.as_deref(), Some("Aé"));
    assert_eq!(info.reason.as_deref(), Some("é"));
    assert_eq!(info.location.as_deref(), Some("日本"));
    assert_eq!(info.contact_info.as_deref(), Some("plain"));
}
