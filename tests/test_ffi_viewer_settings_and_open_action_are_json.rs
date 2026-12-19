//! The C ABI reports the catalog's viewer settings and its open action as
//! JSON, in the shapes the language bindings hand on to their callers.

use pdf_oxide::ffi::*;
use std::ffi::CStr;

const FIXTURE: &str = "tests/fixtures/viewer_settings_open_action.pdf";

fn take(ptr: *mut std::os::raw::c_char) -> String {
    assert!(!ptr.is_null());
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string();
    free_string(ptr);
    text
}

fn open(bytes: &[u8]) -> *mut pdf_oxide::PdfDocument {
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null(), "open: {err}");
    doc
}

#[test]
fn test_viewer_settings_json_carries_the_catalog_entries() {
    let doc = open(&std::fs::read(FIXTURE).unwrap());
    let mut err = -1;
    let text = take(pdf_document_get_viewer_settings(doc, &mut err));
    assert_eq!(err, 0);
    pdf_document_free(doc);
    let v: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    assert_eq!(v["page_mode"], "UseOutlines", "{text}");
    assert_eq!(v["page_layout"], "TwoColumnLeft", "{text}");
    assert_eq!(v["preferences"]["hide_toolbar"], true, "{text}");
    assert_eq!(v["preferences"]["right_to_left"], true, "{text}");
}

#[test]
fn test_open_action_json_is_the_destination_the_document_opens_at() {
    let doc = open(&std::fs::read(FIXTURE).unwrap());
    let mut err = -1;
    let text = take(pdf_document_get_open_action(doc, &mut err));
    assert_eq!(err, 0);
    pdf_document_free(doc);
    let v: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    assert_eq!(v["kind"], "destination", "{text}");
    assert_eq!(v["destination"]["type"], "explicit", "{text}");
    assert_eq!(v["destination"]["page"], 0, "{text}");
    assert_eq!(v["destination"]["fit"], "Fit", "{text}");
}

#[test]
fn test_open_action_json_is_null_without_an_open_action() {
    let bytes = std::fs::read("tests/fixtures/simple.pdf").unwrap();
    let doc = open(&bytes);
    let mut err = -1;
    let text = take(pdf_document_get_open_action(doc, &mut err));
    assert_eq!(err, 0);
    pdf_document_free(doc);
    assert_eq!(text, "null");
}

#[test]
fn test_open_action_json_refuses_a_null_handle() {
    let mut err = -1;
    assert!(pdf_document_get_open_action(std::ptr::null_mut(), &mut err).is_null());
    assert_eq!(err, 1);
}
