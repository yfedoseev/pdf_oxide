//! The C ABI's Markdown, HTML and plain-text conversions take the conversion
//! options as JSON, so a language wrapper over the C ABI can turn an option
//! off or on as the Rust `ConversionOptions` can. An option the library does
//! not know is refused, not ignored.
//!
//! The page carries a running header marked as an artifact. ISO 32000-1:2008
//! §14.8.2.2.1: "Artifacts ... are not part of the author's original
//! content", which is why a conversion may be asked to leave them out.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::ffi::*;
use pdf_oxide::PdfDocument;
use std::ffi::{CStr, CString};

const HEADER: &str = "Running header";
const BODY: &str = "Body paragraph";

fn page() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>",
    );
    let content = format!(
        "/Artifact BMC BT /F1 9 Tf 72 760 Td ({HEADER}) Tj ET EMC \
         BT /F1 11 Tf 72 600 Td ({BODY}) Tj ET"
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(&mut buf, &mut off, 5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    write_xref(&mut buf, &off);
    buf
}

/// Take a string the C ABI returned, or `None` with the error code.
fn take(p: *mut std::os::raw::c_char, err: i32) -> Result<String, i32> {
    if p.is_null() {
        return Err(err);
    }
    let s = unsafe { CStr::from_ptr(p) }.to_str().unwrap().to_string();
    free_string(p);
    Ok(s)
}

type PageConversion = extern "C" fn(
    *mut PdfDocument,
    i32,
    *const std::os::raw::c_char,
    *mut i32,
) -> *mut std::os::raw::c_char;
type AllConversion = extern "C" fn(
    *mut PdfDocument,
    *const std::os::raw::c_char,
    *mut i32,
) -> *mut std::os::raw::c_char;

#[test]
fn test_every_conversion_takes_options_that_change_its_output() {
    let bytes = page();
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null(), "open: {err}");

    let without_artifacts = CString::new(r#"{"include_artifacts": false}"#).unwrap();
    let pages: [(&str, PageConversion); 3] = [
        ("markdown", pdf_document_to_markdown_with_options),
        ("html", pdf_document_to_html_with_options),
        ("plain text", pdf_document_to_plain_text_with_options),
    ];
    for (name, convert) in pages {
        let mut err = -1;
        let default = take(convert(doc, 0, std::ptr::null(), &mut err), err).unwrap();
        assert!(default.contains(HEADER) && default.contains(BODY), "{name}: {default}");
        let mut err = -1;
        let trimmed = take(convert(doc, 0, without_artifacts.as_ptr(), &mut err), err).unwrap();
        assert!(!trimmed.contains(HEADER) && trimmed.contains(BODY), "{name}: {trimmed}");
    }
    let all: [(&str, AllConversion); 3] = [
        ("markdown", pdf_document_to_markdown_all_with_options),
        ("html", pdf_document_to_html_all_with_options),
        ("plain text", pdf_document_to_plain_text_all_with_options),
    ];
    for (name, convert) in all {
        let mut err = -1;
        let trimmed = take(convert(doc, without_artifacts.as_ptr(), &mut err), err).unwrap();
        assert!(!trimmed.contains(HEADER) && trimmed.contains(BODY), "{name} all: {trimmed}");
    }

    // A misspelt option, a value of the wrong type and text that is not JSON
    // are refused with ERR_INVALID_ARG rather than converted with defaults.
    for bad in [
        r#"{"include_artefacts": false}"#,
        r#"{"preserve_layout": 1}"#,
        "{",
    ] {
        let bad = CString::new(bad).unwrap();
        let mut err = 0;
        let out = pdf_document_to_html_with_options(doc, 0, bad.as_ptr(), &mut err);
        assert!(out.is_null(), "{bad:?} was accepted");
        assert_eq!(err, 1, "{bad:?}");
        err = 0;
        let out = pdf_document_to_plain_text_all_with_options(doc, bad.as_ptr(), &mut err);
        assert!(out.is_null());
        assert_eq!(err, 1);
    }
    let mut err = 0;
    let out = pdf_document_to_markdown_with_options(doc, -1, std::ptr::null(), &mut err);
    assert!(out.is_null());
    assert_ne!(err, 0);
    pdf_document_free(doc);
}
