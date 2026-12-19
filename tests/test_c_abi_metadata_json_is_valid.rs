//! The C ABI's page-label and XMP getters return valid JSON for any value.
//!
//! Both built their JSON by hand and escaped only quotes, so a label prefix or
//! an XMP value with a backslash or a control character gave invalid JSON to
//! every binding that parses it.
#![cfg(not(target_arch = "wasm32"))]

use pdf_oxide::ffi::{free_string, pdf_document_get_page_labels, pdf_document_get_xmp_metadata};
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let xmp = "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description rdf:about=\"\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\"><dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">C:\\dir\ttab</rdf:li></rdf:Alt></dc:title></rdf:Description></rdf:RDF></x:xmpmeta>";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Metadata 4 0 R \
         /PageLabels << /Nums [0 << /S /D /P (A\\\\B-) >>] >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>".to_string(),
        format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{xmp}\nendstream",
            xmp.len() + 1
        ),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn call(
    f: extern "C" fn(*mut PdfDocument, *mut i32) -> *mut std::ffi::c_char,
) -> serde_json::Value {
    let doc = {
        let bytes = pdf();
        let mut open_code = -1;
        let doc = pdf_oxide::ffi::pdf_document_open_from_bytes(
            bytes.as_ptr(),
            bytes.len(),
            &mut open_code,
        );
        assert_eq!(open_code, 0);
        doc
    };
    let mut code = -1;
    let ptr = f(doc, &mut code);
    assert_eq!(code, 0);
    let json = unsafe { std::ffi::CStr::from_ptr(ptr) }
        .to_str()
        .unwrap()
        .to_string();
    free_string(ptr);
    pdf_oxide::ffi::pdf_document_free(doc);
    serde_json::from_str(&json).unwrap_or_else(|e| panic!("invalid JSON ({e}): {json}"))
}

#[test]
fn test_page_label_json_is_valid_with_a_backslash() {
    let v = call(pdf_document_get_page_labels);
    assert_eq!(v[0]["label"], "A\\B-1");
}

#[test]
fn test_xmp_json_is_valid_with_a_backslash_and_a_tab() {
    let v = call(pdf_document_get_xmp_metadata);
    assert_eq!(v["title"], "C:\\dir\ttab");
}
