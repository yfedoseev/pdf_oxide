//! The C ABI opens a document encrypted for a certificate holder with the
//! recipient's certificate and private key, and fails with an error code
//! and message when the key material is not that of a recipient.
#![cfg(feature = "signatures")]

use pdf_oxide::ffi::*;
use pdf_oxide::signatures::SigningCredentials;
use std::ffi::CStr;

const FIXTURE: &str = "tests/fixtures/certificate_encrypted.pdf";

fn recipient() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").unwrap();
    SigningCredentials::from_pkcs12(&p12, "testpass").unwrap()
}

fn stranger() -> SigningCredentials {
    SigningCredentials::from_pem(
        &std::fs::read_to_string("tests/fixtures/other_recipient_cert.pem").unwrap(),
        &std::fs::read_to_string("tests/fixtures/other_recipient_key.pem").unwrap(),
    )
    .unwrap()
}

fn open() -> *mut pdf_oxide::PdfDocument {
    let bytes = std::fs::read(FIXTURE).unwrap();
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null(), "open: {err}");
    doc
}

fn authenticate(doc: *mut pdf_oxide::PdfDocument, cert: &[u8], key: &[u8]) -> (bool, i32) {
    let mut err = -1;
    let ok = pdf_document_authenticate_with_certificate(
        doc,
        cert.as_ptr(),
        cert.len(),
        key.as_ptr(),
        key.len(),
        &mut err,
    );
    (ok, err)
}

fn page_text(doc: *mut pdf_oxide::PdfDocument) -> String {
    let mut err = -1;
    let ptr = pdf_document_extract_text(doc, 0, &mut err);
    if ptr.is_null() {
        return String::new();
    }
    let text = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    free_string(ptr);
    text
}

#[test]
fn test_the_recipient_certificate_and_key_open_the_document() {
    let doc = open();
    assert!(!page_text(doc).contains("Recipient only"));
    let creds = recipient();
    assert_eq!(authenticate(doc, &creds.certificate, &creds.private_key), (true, 0));
    assert!(page_text(doc).contains("Recipient only"));
    pdf_document_free(doc);
}

#[test]
fn test_a_certificate_with_no_envelope_is_an_error_not_a_quiet_false() {
    let doc = open();
    let other = stranger();
    let (ok, err) = authenticate(doc, &other.certificate, &other.private_key);
    assert!(!ok);
    assert_ne!(err, 0, "a certificate the document is not encrypted for must report an error");
    let ptr = pdf_oxide_last_error_message();
    assert!(!ptr.is_null(), "the failure carries a message");
    let message = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    free_string(ptr);
    assert!(message.contains("certificate"), "{message}");
    assert!(!page_text(doc).contains("Recipient only"));
    pdf_document_free(doc);
}

#[test]
fn test_the_recipient_certificate_with_another_key_is_an_error() {
    let doc = open();
    let (ok, err) = authenticate(doc, &recipient().certificate, &stranger().private_key);
    assert!(!ok);
    assert_ne!(err, 0);
    assert!(!page_text(doc).contains("Recipient only"));
    pdf_document_free(doc);
}

#[test]
fn test_certificate_authentication_refuses_null_arguments() {
    let doc = open();
    let mut err = -1;
    assert!(!pdf_document_authenticate_with_certificate(
        doc,
        std::ptr::null(),
        0,
        std::ptr::null(),
        0,
        &mut err
    ));
    assert_eq!(err, 1);
    let ptr = pdf_oxide_last_error_message();
    assert!(!ptr.is_null(), "a refused argument carries a message");
    let message = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    free_string(ptr);
    assert!(message.contains("certificate"), "{message}");
    pdf_document_free(doc);
}
