//! `pdf_document_search_page` searches the page it is given and no other.
//!
//! It built its options with `with_page_range(page, page + 1)`, and that range
//! is inclusive at both ends — the Python binding passes `(page, page)` for the
//! same call — so a C caller searching page 0 also got page 1's matches, each
//! reported with its own page number. A negative index was cast to `usize`,
//! and `page + 1` overflowed — a panic inside an `extern "C"` function, which
//! aborts the caller's process. The call now searches exactly one page and
//! refuses a negative one.

#![allow(clippy::missing_safety_doc)]

mod common;

use pdf_oxide::ffi::*;
use std::ffi::CString;

/// Error code the C ABI reports for a bad argument.
const ERR_INVALID_ARG: i32 = 1;

fn two_pages_needle_on_second() -> Vec<u8> {
    common::build_pdf_with_page_extras(2, |i| {
        if i == 1 {
            "BT /F1 12 Tf 72 650 Td (needle) Tj ET".to_string()
        } else {
            String::new()
        }
    })
}

fn search(doc: *mut pdf_oxide::PdfDocument, page: i32) -> (i32, i32) {
    let term = CString::new("needle").unwrap();
    let mut err = -1;
    let results = pdf_document_search_page(doc, page, term.as_ptr(), false, &mut err);
    let count = pdf_oxide_search_result_count(results);
    if !results.is_null() {
        pdf_oxide_search_result_free(results);
    }
    (count, err)
}

#[test]
fn test_search_page_does_not_report_the_next_page() {
    let bytes = two_pages_needle_on_second();
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null());
    assert_eq!(search(doc, 0).0, 0, "page 0 has no needle");
    assert_eq!(search(doc, 1).0, 1, "page 1 has one");
    pdf_document_free(doc);
}

#[test]
fn test_search_page_refuses_a_negative_index() {
    let bytes = two_pages_needle_on_second();
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert_eq!(search(doc, -1).1, ERR_INVALID_ARG);
    pdf_document_free(doc);
}
