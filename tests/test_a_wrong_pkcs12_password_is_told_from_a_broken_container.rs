//! A PKCS#12 container opened with the wrong password is refused as a wrong
//! password, not as a malformed file.
//!
//! The container's MAC is keyed by its password, and its shrouded key
//! decrypts to garbage under a wrong one (PKCS#12, RFC 7292 §5; PKCS#5
//! padding), so the two failures say the password is wrong. A binding tells
//! its user "wrong password" from "not a PKCS#12 file" only if the C ABI
//! gives them different codes: an invalid argument (1) for the password, a
//! parse error (3) for the data.
#![cfg(feature = "signatures")]
#![allow(clippy::missing_safety_doc)]

use pdf_oxide::error::Error;
use pdf_oxide::ffi::*;
use pdf_oxide::signatures::SigningCredentials;
use std::ffi::CString;

fn container() -> Vec<u8> {
    std::fs::read("tests/fixtures/test_signing.p12").expect("the test container")
}

fn load(data: &[u8], password: &str) -> i32 {
    let password = CString::new(password).unwrap();
    let mut code = -1;
    let handle = pdf_certificate_load_from_bytes(
        data.as_ptr() as *const _,
        data.len() as i32,
        password.as_ptr(),
        &mut code,
    );
    if !handle.is_null() {
        pdf_certificate_free(handle);
    }
    code
}

#[test]
fn test_a_wrong_password_is_not_a_parse_error() {
    let Err(err) = SigningCredentials::from_pkcs12(&container(), "not the password") else {
        panic!("a wrong password is refused");
    };
    assert!(matches!(err, Error::InvalidOperation(_)), "{err:?}");
    assert!(err.to_string().contains("password"), "{err}");
}

#[test]
fn test_the_c_abi_tells_a_wrong_password_from_a_broken_container() {
    assert_eq!(load(&container(), "testpass"), 0);
    assert_eq!(load(&container(), "not the password"), 1, "a wrong password");
    let mut broken = container();
    broken.truncate(40);
    assert_eq!(load(&broken, "testpass"), 3, "not a container");
}
