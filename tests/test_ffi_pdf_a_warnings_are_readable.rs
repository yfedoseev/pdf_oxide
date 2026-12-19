//! A PDF/A verdict's warnings are readable through the C ABI.
//!
//! The C ABI counted a PDF/A result's warnings (`pdf_pdf_a_warning_count`)
//! but had no call to read one, unlike PDF/UA (`pdf_pdf_ua_get_warning`).
//! Bindings that wanted the warnings asked `pdf_pdf_a_get_error` for indices
//! past the last error, which is out of range. `pdf_pdf_a_get_warning` now
//! reads warning `index` the way `pdf_pdf_a_get_error` reads an error.

mod common;

use pdf_oxide::ffi::*;
use std::ffi::CStr;

const ERR_SUCCESS: i32 = 0;
const ERR_INVALID_ARG: i32 = 1;
const ERR_INVALID_PAGE: i32 = 6;

fn validate() -> (*mut pdf_oxide::PdfDocument, *mut FfiPdfAResults) {
    // A page without an output intent: PDF/A warns about device colours.
    let bytes = common::one_page("BT /F1 12 Tf 72 700 Td (Hello) Tj ET");
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert_eq!(err, ERR_SUCCESS);
    // Level 2 is PDF/A-2b.
    let results = pdf_validate_pdf_a_level(doc, 2, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    assert!(!results.is_null());
    (doc, results)
}

#[test]
fn test_every_counted_pdf_a_warning_reads_as_text() {
    let (doc, results) = validate();
    let count = pdf_pdf_a_warning_count(results);
    assert!(count > 0, "the document draws a warning");
    for i in 0..count {
        let mut err = -1;
        let ptr = pdf_pdf_a_get_warning(results, i, &mut err);
        assert_eq!(err, ERR_SUCCESS);
        assert!(!ptr.is_null());
        let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string();
        free_string(ptr);
        assert!(!text.is_empty(), "warning {i} has a message");
    }
    pdf_pdf_a_results_free(results);
    pdf_document_free(doc);
}

#[test]
fn test_a_pdf_a_warning_index_out_of_range_is_refused() {
    let (doc, results) = validate();
    let count = pdf_pdf_a_warning_count(results);
    let mut err = -1;
    assert!(pdf_pdf_a_get_warning(results, count, &mut err).is_null());
    assert_eq!(err, ERR_INVALID_PAGE);
    assert!(pdf_pdf_a_get_warning(results, -1, &mut err).is_null());
    assert_eq!(err, ERR_INVALID_ARG);
    assert!(pdf_pdf_a_get_warning(std::ptr::null(), 0, &mut err).is_null());
    assert_eq!(err, ERR_INVALID_ARG);
    pdf_pdf_a_results_free(results);
    pdf_document_free(doc);
}
