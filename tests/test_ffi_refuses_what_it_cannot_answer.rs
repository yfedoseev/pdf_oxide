//! The C ABI refuses a request it cannot answer instead of answering another.
//!
//! - `pdf_validate_pdf_a_level`, `pdf_validate_pdf_x_level` and
//!   `pdf_validate_pdf_ua` mapped every level they did not recognise onto a
//!   default (PDF/A-2b, PDF/X-4, PDF/UA-1) and returned that level's verdict
//!   with `ERR_SUCCESS`. A caller passing a level from a newer header, or a
//!   plain typo, got a compliance verdict for a standard it did not ask about.
//! - `pdf_estimate_render_time` ignored its arguments and returned 100 with
//!   `ERR_SUCCESS` — a fabricated measurement, for any document and any page,
//!   including a null one.
//!
//! Each now reports `ERR_INVALID_ARG` for an argument it cannot use and
//! `ERR_UNSUPPORTED` for the estimate it does not compute.

#![allow(clippy::missing_safety_doc)]

mod common;

use pdf_oxide::ffi::*;

const ERR_SUCCESS: i32 = 0;
const ERR_INVALID_ARG: i32 = 1;
const ERR_UNSUPPORTED: i32 = 8;

fn open() -> *mut pdf_oxide::PdfDocument {
    let bytes = common::one_page("BT /F1 12 Tf 72 700 Td (Hello) Tj ET");
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null());
    doc
}

#[test]
fn test_unknown_pdf_a_level_is_refused() {
    let doc = open();
    let mut err = -1;
    let known = pdf_validate_pdf_a_level(doc, 0, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    pdf_pdf_a_results_free(known);
    let r = pdf_validate_pdf_a_level(doc, 99, &mut err);
    assert!(r.is_null());
    assert_eq!(err, ERR_INVALID_ARG);
    pdf_document_free(doc);
}

#[test]
fn test_unknown_pdf_x_level_is_refused() {
    let doc = open();
    let mut err = -1;
    let r = pdf_validate_pdf_x_level(doc, 99, &mut err);
    assert!(r.is_null());
    assert_eq!(err, ERR_INVALID_ARG);
    pdf_document_free(doc);
}

#[test]
fn test_unknown_pdf_ua_level_is_refused() {
    let doc = open();
    let mut err = -1;
    let known = pdf_validate_pdf_ua(doc, 1, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    pdf_pdf_ua_results_free(known);
    let r = pdf_validate_pdf_ua(doc, 7, &mut err);
    assert!(r.is_null());
    assert_eq!(err, ERR_INVALID_ARG);
    pdf_document_free(doc);
}

#[test]
fn test_render_time_estimate_is_not_fabricated() {
    let doc = open();
    let mut err = -1;
    let ms = pdf_estimate_render_time(doc as *const std::ffi::c_void, 0, &mut err);
    assert_eq!((ms, err), (-1, ERR_UNSUPPORTED));
    let ms = pdf_estimate_render_time(std::ptr::null(), 0, &mut err);
    assert_eq!((ms, err), (-1, ERR_INVALID_ARG));
    pdf_document_free(doc);
}
