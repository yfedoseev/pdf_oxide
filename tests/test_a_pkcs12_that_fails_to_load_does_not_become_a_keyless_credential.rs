//! `pdf_certificate_load_from_bytes` fails closed when a PKCS#12 container
//! cannot be opened, and a credential that carries no private key cannot
//! sign.
//!
//! The loader tried `from_pkcs12` and, on *any* error, fell through to
//! `from_der` — so a `.p12` presented with the wrong password was handed
//! back as a certificate-only credential with `ERR_SUCCESS`, and the caller
//! learned that its key had not loaded only when the signature it had
//! already written failed to verify (an earlier report's symptom). Signing is a
//! security operation and fails closed: a PKCS#12 that does not open is an
//! error, the DER fallback is reserved for input that *is* a bare X.509
//! certificate, and a credential without a key is refused by the signing
//! entry points with `ERR_INVALID_ARG` rather than producing a CMS blob
//! that cannot verify.
//!
//! Fixtures: `tests/fixtures/test_signing.p12` (password `testpass`) and
//! the bare DER certificate the certificate-accessor tests carry inline.

#![cfg(feature = "signatures")]
#![allow(unused_unsafe)]

use pdf_oxide::ffi::*;
use std::ffi::CString;

const ERR_SUCCESS: i32 = 0;
const ERR_INVALID_ARG: i32 = 1;

fn cstring(s: &str) -> CString {
    CString::new(s).unwrap()
}

fn load(bytes: &[u8], password: &str) -> (*mut std::ffi::c_void, i32) {
    let pw = cstring(password);
    let mut ec: i32 = -1;
    let h = unsafe {
        pdf_certificate_load_from_bytes(bytes.as_ptr(), bytes.len() as i32, pw.as_ptr(), &mut ec)
    };
    (h, ec)
}

fn minimal_pdf() -> (*mut u8, usize) {
    let mut ec = -1;
    let builder = unsafe { pdf_document_builder_create(&mut ec) };
    assert_eq!(ec, 0);
    let page = unsafe { pdf_document_builder_letter_page(builder, &mut ec) };
    assert_eq!(ec, 0);
    assert_eq!(unsafe { pdf_page_builder_done(page, &mut ec) }, 0);
    let mut len = 0usize;
    let ptr = unsafe { pdf_document_builder_build(builder, &mut len, &mut ec) };
    assert_eq!(ec, 0);
    unsafe { pdf_document_builder_free(builder) };
    (ptr, len)
}

/// The bare DER certificate from `tests/test_certificate_accessors.rs`.
fn bare_certificate_der() -> Vec<u8> {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD
        .decode(concat!(
            "MIIDUzCCAjugAwIBAgIUfhkj31z+E/QK7A7iLG6rE4xCOl8wDQYJKoZIhvcN",
            "AQELBQAwOTEWMBQGA1UEAwwNcGRmb3hpZGUtdGVzdDESMBAGA1UECgwJcGRm",
            "X294aWRlMQswCQYDVQQGEwJVUzAeFw0yNjA0MjIwMTM0MTRaFw0yNzA0MjIw",
            "MTM0MTRaMDkxFjAUBgNVBAMMDXBkZm94aWRlLXRlc3QxEjAQBgNVBAoMCXBk",
            "Zl9veGlkZTELMAkGA1UEBhMCVVMwggEiMA0GCSqGSIb3DQEBAQUAA4IBDwAw",
            "ggEKAoIBAQCyDVh+aci/RdIm2Y0Huc+jpH5pUjhApgZMHUF1ZmTLzXR3NhPI",
            "TNSO8hfe7j554oQw6OUw7FvMa3nt9UXgY4Jn/GMtrqxyZvWx4HZrfJS7zWd5",
            "pHDWRjRfD2ARIMN1vz1brXmKSjyzbYXdvpOhQXUqUJiHnNyqXB0uBdhl2voA",
            "uHWffFewQZUWao2/HdJdOll1d8w2RtFvdNzpEM3UPK2OujbCkyr5Ir4cSqsS",
            "PCcqQD54EtkqZwFOVtpyavrYMeIth1GPyeYduCj2SL0SwOAX2sAfNBeXJgxq",
            "HF3tkbNwyVbPC8S25VgE5irWBcsrNz1Q0tUhwjnwjKP6SXPbJN1JAgMBAAGj",
            "UzBRMB0GA1UdDgQWBBTHeShuQLPDXWF9vHZXRvda8geaZzAfBgNVHSMEGDAW",
            "gBTHeShuQLPDXWF9vHZXRvda8geaZzAPBgNVHRMBAf8EBTADAQH/MA0GCSqG",
            "SIb3DQEBCwUAA4IBAQAy/mQ7JmruHAxCGv+n8M3ADqb5n88WU5YpNRr8t6y+",
            "BOUNRCYOSX1rTqbiZkeDkOGpg/9C0Tq4V51GyJJLpdy2DiyhD/u8Arkuf28/",
            "ZjvaWFbFqz/T95PG/gnajsK1EtFv3aiufnX1uQzyGefPsZ5dgYXmxWLWt4bb",
            "+M8VGLLKlupnke6eIIN9EBGlMEXshq6kaXfyo9+tSzSxn0/bn7FLycgQKlgm",
            "EX5+eW/zPX7SvXS/DPLSNkBeLEo2veiB9hWKzqlje98H9J3RhVB44u5NxZmT",
            "DFtv9buIluD0k8XjL4sExR9HdojXZc43ABWroaO91GUTrwBht9OuCsnQt52x",
        ))
        .expect("valid base64")
}

#[test]
fn test_a_pkcs12_with_the_wrong_password_is_an_error_not_a_keyless_credential() {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    let (handle, ec) = load(&p12, "not-the-password");
    assert!(
        handle.is_null() && ec != ERR_SUCCESS,
        "a PKCS#12 that does not open must fail: got handle null={} code={ec}",
        handle.is_null()
    );
}

#[test]
fn test_the_right_password_still_loads_and_signs() {
    // The control: the fail-closed rule must not refuse the happy path.
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    let (handle, ec) = load(&p12, "testpass");
    assert_eq!(ec, ERR_SUCCESS);
    assert!(!handle.is_null());
    let (pdf, len) = minimal_pdf();
    let mut out_len = 0usize;
    let mut sec = -1;
    let signed = unsafe {
        pdf_sign_bytes(
            pdf,
            len,
            handle,
            cstring("r").as_ptr(),
            cstring("l").as_ptr(),
            &mut out_len,
            &mut sec,
        )
    };
    assert_eq!(sec, ERR_SUCCESS, "signing with a loaded key succeeds");
    assert!(!signed.is_null() && out_len > len);
    unsafe {
        free_bytes(signed);
        free_bytes(pdf);
        pdf_certificate_free(handle);
    }
}

#[test]
fn test_a_bare_certificate_loads_for_inspection_but_cannot_sign() {
    let der = bare_certificate_der();
    let (handle, ec) = load(&der, "");
    assert_eq!(ec, ERR_SUCCESS, "a bare X.509 certificate loads for inspection");
    assert!(!handle.is_null());
    let (pdf, len) = minimal_pdf();
    let mut out_len = 0usize;
    let mut sec = -1;
    let signed = unsafe {
        pdf_sign_bytes(
            pdf,
            len,
            handle,
            cstring("r").as_ptr(),
            cstring("l").as_ptr(),
            &mut out_len,
            &mut sec,
        )
    };
    assert!(
        signed.is_null(),
        "a credential with no private key must not produce a signature"
    );
    assert_eq!(
        sec, ERR_INVALID_ARG,
        "refusing to sign without a key is the caller's mistake, reported as such, not a \
         parse failure of an empty key"
    );
    unsafe {
        free_bytes(pdf);
        pdf_certificate_free(handle);
    }
}

#[test]
fn test_bytes_that_are_neither_are_an_error() {
    let (handle, ec) = load(b"this is not a certificate of any kind", "");
    assert!(handle.is_null() && ec != ERR_SUCCESS, "code={ec}");
}
