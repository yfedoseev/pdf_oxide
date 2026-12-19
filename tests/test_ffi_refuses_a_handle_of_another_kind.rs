//! The C ABI refuses a handle of another kind instead of reinterpreting it.
//!
//! Every handle is a pointer to a library allocation, and several handle
//! families share `void *` in the C header. A binding that passed one kind
//! where another was expected had the library read one structure as another
//! and, through a `_free`, release it with the wrong layout: silent memory
//! corruption in the host process.
//!
//! Each handle allocation now begins with a tag naming its kind, checked on
//! entry. A handle of another kind, or a pointer the library did not hand
//! out, is refused with `ERR_INVALID_ARG` and a message naming the kind the
//! call expected; a `_free` given one releases nothing.

mod common;

use pdf_oxide::ffi::*;
use std::ffi::{c_void, CStr};

const ERR_SUCCESS: i32 = 0;
const ERR_INVALID_ARG: i32 = 1;

fn open() -> *mut pdf_oxide::PdfDocument {
    let bytes = common::one_page("BT /F1 12 Tf 72 700 Td (Hello) Tj ET");
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert_eq!(err, ERR_SUCCESS);
    assert!(!doc.is_null());
    doc
}

fn last_message() -> String {
    let ptr = pdf_oxide_last_error_message();
    assert!(!ptr.is_null(), "a refused handle leaves a message");
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string();
    free_string(ptr);
    text
}

fn page_count(doc: *mut pdf_oxide::PdfDocument) -> i32 {
    let mut err = -1;
    let n = pdf_document_get_page_count(doc, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    n
}

#[test]
fn test_a_document_passed_where_an_editor_is_expected_is_refused() {
    let doc = open();
    let mut err = -1;
    let rc = pdf_editor_import_fdf_bytes(doc as *const c_void, std::ptr::null(), 0, &mut err);
    assert_eq!(rc, -1);
    assert_eq!(err, ERR_INVALID_ARG);
    assert!(last_message().contains("DocumentEditor"));
    // The document was not touched.
    assert_eq!(page_count(doc), 1);
    pdf_document_free(doc);
}

#[test]
fn test_a_builder_passed_where_a_document_is_expected_is_refused() {
    let mut err = -1;
    let builder = pdf_document_builder_create(&mut err);
    assert_eq!(err, ERR_SUCCESS);
    let n = pdf_document_get_page_count(builder as *mut pdf_oxide::PdfDocument, &mut err);
    assert_eq!(n, -1);
    assert_eq!(err, ERR_INVALID_ARG);
    assert!(last_message().contains("PdfDocument"));
    pdf_document_builder_free(builder);
}

#[test]
fn test_freeing_a_handle_through_another_kinds_free_releases_nothing() {
    let doc = open();
    document_editor_free(doc as *mut pdf_oxide::editor::DocumentEditor);
    pdf_pdf_a_results_free(doc as *mut FfiPdfAResults);
    // Still a live document.
    assert_eq!(page_count(doc), 1);
    pdf_document_free(doc);
}

#[test]
fn test_a_pointer_the_library_did_not_hand_out_is_refused() {
    let bytes = common::one_page("BT /F1 12 Tf 72 700 Td (Hello) Tj ET");
    let raw = Box::into_raw(Box::new(pdf_oxide::PdfDocument::from_bytes(bytes).unwrap()));
    let mut err = -1;
    let n = pdf_document_get_page_count(raw, &mut err);
    assert_eq!(n, -1);
    assert_eq!(err, ERR_INVALID_ARG);
    drop(unsafe { Box::from_raw(raw) });
}

#[test]
fn test_a_handle_of_the_right_kind_still_works_after_a_refusal() {
    let doc = open();
    let mut err = -1;
    pdf_document_get_page_count(std::ptr::null_mut(), &mut err);
    assert_eq!(err, ERR_INVALID_ARG);
    assert_eq!(page_count(doc), 1);
    assert!(pdf_oxide_last_error_message().is_null(), "a success clears the message");
    pdf_document_free(doc);
}

#[cfg(feature = "signatures")]
#[test]
fn test_a_document_passed_where_a_signature_is_expected_is_refused() {
    let doc = open();
    let mut err = -1;
    let rc = pdf_signature_verify(doc as *const c_void, &mut err);
    assert_eq!(rc, -1);
    assert_eq!(err, ERR_INVALID_ARG);
    assert!(last_message().contains("signature"));
    pdf_dss_free(doc as *mut c_void);
    pdf_certificate_free(doc as *mut c_void);
    pdf_timestamp_free(doc as *mut c_void);
    assert_eq!(page_count(doc), 1);
    pdf_document_free(doc);
}

#[cfg(feature = "signatures")]
#[test]
fn test_an_editor_passed_where_a_document_handle_is_expected_is_refused() {
    let bytes = common::one_page("BT /F1 12 Tf 72 700 Td (Hello) Tj ET");
    let mut err = -1;
    let editor = document_editor_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert_eq!(err, ERR_SUCCESS);
    let dss = pdf_document_get_dss(editor as *const c_void, &mut err);
    assert!(dss.is_null());
    assert_eq!(err, ERR_INVALID_ARG);
    document_editor_free(editor);
}
