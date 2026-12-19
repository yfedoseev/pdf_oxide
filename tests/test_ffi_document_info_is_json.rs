//! The C ABI reports the document information dictionary as one JSON object,
//! every key present, with `null` for an entry the document does not carry.
//! Escaping is JSON's own: a backslash or a quote in a title survives.

mod common;

use pdf_oxide::ffi::*;
use std::ffi::CStr;

#[test]
fn test_document_info_json_reads_back_every_field() {
    let bytes = common::build_pdf_with_page_extras(1, |_| String::new());
    // Add an information dictionary to the trailer (after every offset).
    let bytes = String::from_utf8_lossy(&bytes)
        .replace(
            "/Root 1 0 R",
            r#"/Root 1 0 R /Info << /Title (A \\ "quoted" title) /Producer (Press) >>"#,
        )
        .into_bytes();
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null(), "open: {err}");
    let json = pdf_document_get_info_json(doc, &mut err);
    assert_eq!(err, 0);
    let text = unsafe { CStr::from_ptr(json) }
        .to_str()
        .unwrap()
        .to_string();
    free_string(json);
    pdf_document_free(doc);

    let v: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    assert_eq!(v["title"], r#"A \ "quoted" title"#);
    assert_eq!(v["producer"], "Press");
    for key in [
        "author",
        "subject",
        "keywords",
        "creator",
        "creation_date",
        "mod_date",
    ] {
        assert!(v.get(key).is_some_and(|x| x.is_null()), "{key}: {text}");
    }
}

#[test]
fn test_document_info_json_refuses_a_null_handle() {
    let mut err = -1;
    assert!(pdf_document_get_info_json(std::ptr::null_mut(), &mut err).is_null());
    assert_eq!(err, 1);
}
