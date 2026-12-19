//! The C ABI's `pdf_document_open_with_password` opens a document with its
//! user or owner password and refuses one that opens neither with code 1 (an
//! invalid argument: the password is what is wrong) and a message, instead of
//! returning a handle to a document that is still locked. A document that is
//! not encrypted opens whatever the password; a locked document's text read
//! through the C ABI fails with the same code.

use pdf_oxide::ffi::*;
use std::ffi::{CStr, CString};

const LOCKED: &str = "tests/fixtures/password_locked.pdf";

fn open_with(path: &str, password: &str) -> (*mut pdf_oxide::PdfDocument, i32) {
    let path = CString::new(path).unwrap();
    let password = CString::new(password).unwrap();
    let mut err = -1;
    let doc = pdf_document_open_with_password(path.as_ptr(), password.as_ptr(), &mut err);
    (doc, err)
}

fn text(doc: *mut pdf_oxide::PdfDocument) -> Result<String, i32> {
    let mut err = -1;
    let ptr = pdf_document_extract_text(doc, 0, &mut err);
    if ptr.is_null() {
        return Err(err);
    }
    let t = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    free_string(ptr);
    Ok(t)
}

#[test]
fn test_the_user_and_the_owner_password_open_the_document() {
    for password in ["user-secret", "owner-secret"] {
        let (doc, err) = open_with(LOCKED, password);
        assert!(!doc.is_null(), "{password}: {err}");
        assert!(text(doc).unwrap().contains("Behind a password"));
        pdf_document_free(doc);
    }
}

#[test]
fn test_a_wrong_password_is_refused_with_code_one_and_a_message() {
    let (doc, err) = open_with(LOCKED, "wrong");
    assert!(doc.is_null(), "no handle for a password that does not open the document");
    assert_eq!(err, 1);
    let msg = pdf_oxide_last_error_message();
    assert!(!msg.is_null());
    free_string(msg);
}

#[test]
fn test_a_document_that_is_not_encrypted_opens_with_any_password() {
    let (doc, err) = open_with("tests/fixtures/read_surface.pdf", "anything");
    assert!(!doc.is_null(), "{err}");
    pdf_document_free(doc);
}

#[test]
fn test_a_locked_documents_text_is_refused_with_code_one() {
    let path = CString::new(LOCKED).unwrap();
    let mut err = -1;
    let doc = pdf_document_open(path.as_ptr(), &mut err);
    assert!(!doc.is_null(), "{err}");
    assert_eq!(text(doc), Err(1));
    pdf_document_free(doc);
}
