//! The C ABI signs into a document's existing, empty signature field by its
//! fully qualified name, the way the Rust signer does, and fails with an
//! error code and message when the field cannot take the signature.
#![cfg(feature = "signatures")]

use pdf_oxide::ffi::*;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::signatures::enumerate_signatures;
use pdf_oxide::PdfDocument;
use std::ffi::{c_void, CStr, CString};

const FIXTURE: &str = "tests/fixtures/empty_signature_field.pdf";

fn certificate() -> *mut c_void {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").unwrap();
    let password = CString::new("testpass").unwrap();
    let mut err = -1;
    let cert = pdf_certificate_load_from_bytes(
        p12.as_ptr(),
        p12.len() as i32,
        password.as_ptr(),
        &mut err,
    );
    assert!(!cert.is_null(), "certificate: {err}");
    cert
}

/// Sign the fixture into `field`: the signed bytes, or the error code and
/// the last error message.
fn sign_into(pdf: &[u8], field: Option<&str>) -> Result<Vec<u8>, (i32, String)> {
    let cert = certificate();
    let field = field.map(|f| CString::new(f).unwrap());
    let reason = CString::new("Approved").unwrap();
    let mut out_len = 0usize;
    let mut err = -1;
    let out = unsafe {
        pdf_sign_bytes_into_field(
            pdf.as_ptr(),
            pdf.len(),
            cert,
            field.as_ref().map_or(std::ptr::null(), |f| f.as_ptr()),
            reason.as_ptr(),
            std::ptr::null(),
            &mut out_len,
            &mut err,
        )
    };
    pdf_certificate_free(cert);
    if out.is_null() {
        let msg = pdf_oxide_last_error_message();
        let text = if msg.is_null() {
            String::new()
        } else {
            let t = unsafe { CStr::from_ptr(msg) }
                .to_string_lossy()
                .into_owned();
            free_string(msg);
            t
        };
        return Err((err, text));
    }
    assert_eq!(err, 0);
    let bytes = unsafe { std::slice::from_raw_parts(out, out_len) }.to_vec();
    free_bytes(out);
    Ok(bytes)
}

#[test]
fn test_the_c_abi_signs_into_the_named_field_and_adds_no_second_one() {
    let pdf = std::fs::read(FIXTURE).unwrap();
    let signed = sign_into(&pdf, Some("Approval")).expect("signed");
    let doc = PdfDocument::from_bytes(signed).unwrap();
    let signatures = enumerate_signatures(&doc).unwrap();
    assert_eq!(signatures.len(), 1);
    assert_eq!(signatures[0].reason.as_deref(), Some("Approved"));
    let field = doc.load_object(ObjectRef::new(5, 0)).unwrap();
    assert!(
        matches!(field.as_dict().and_then(|d| d.get("V")), Some(Object::Reference(_))),
        "the named field holds the signature"
    );
}

#[test]
fn test_the_c_abi_refuses_a_field_the_document_does_not_have() {
    let pdf = std::fs::read(FIXTURE).unwrap();
    let (code, message) = sign_into(&pdf, Some("Missing")).expect_err("no such field");
    assert_ne!(code, 0);
    assert!(!message.is_empty(), "the failure carries a message");
}

#[test]
fn test_the_c_abi_refuses_a_field_that_is_already_signed() {
    let pdf = std::fs::read(FIXTURE).unwrap();
    let signed = sign_into(&pdf, Some("Approval")).expect("signed");
    let (code, _) = sign_into(&signed, Some("Approval")).expect_err("signed twice");
    assert_ne!(code, 0);
}

#[test]
fn test_the_c_abi_refuses_a_missing_field_name() {
    let pdf = std::fs::read(FIXTURE).unwrap();
    let (code, _) = sign_into(&pdf, None).expect_err("a field name is required");
    assert_eq!(code, 1, "a null field name is an invalid argument");
}
