//! `pdf_document_get_page_labels` gives the label of every page (§12.4.2), and
//! an error where the document's pages cannot be counted: an empty list would
//! read as the answer for a document without pages.

mod common;

use pdf_oxide::ffi::{
    free_string, pdf_document_free, pdf_document_get_page_labels, pdf_document_open_from_bytes,
};

/// What the C call returns for `pdf`, or its error code.
fn page_labels(pdf: &[u8]) -> Result<String, i32> {
    let mut error = -1;
    let document = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut error);
    assert!(!document.is_null(), "error {error}");
    let json = pdf_document_get_page_labels(document, &mut error);
    let result = if json.is_null() {
        Err(error)
    } else {
        // SAFETY: a string the call returned, freed below.
        let text = unsafe { std::ffi::CStr::from_ptr(json) };
        Ok(text.to_str().unwrap().to_owned())
    };
    free_string(json);
    pdf_document_free(document);
    result
}

#[test]
fn test_roman_then_decimal_labels_are_given_page_by_page() {
    let labels = "<< /Nums [0 << /S /r >> 2 << /S /D /P (A-) /St 5 >>] >>";
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R /PageLabels {labels} >>"),
        "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".to_string(),
    ];
    objects.resize(5, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] >>".into());
    let objects: Vec<_> = (1..)
        .zip(objects)
        .map(|(id, body)| (id, 0, body.into_bytes()))
        .collect();
    let json = page_labels(&common::build_pdf_from_objects(&objects)).unwrap();
    let json: serde_json::Value = serde_json::from_str(&json).unwrap();
    let expected = serde_json::json!([
        { "page": 0, "label": "i" },
        { "page": 1, "label": "ii" },
        { "page": 2, "label": "A-5" },
    ]);
    assert_eq!(json, expected);
}

#[test]
fn test_pages_that_cannot_be_counted_are_an_error() {
    // Twenty levels of nodes that each list the next one three times: 3^20
    // paths to the one page.
    const PAGE: u32 = 22;
    let mut objects = vec![(1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec())];
    for node in 2..PAGE {
        let kid = format!("{} 0 R", node + 1);
        let body = format!("<< /Type /Pages /Kids [{kid} {kid} {kid}] >>");
        objects.push((node, 0, body.into_bytes()));
    }
    objects.push((PAGE, 0, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] >>".to_vec()));
    let error = page_labels(&common::build_pdf_from_objects(&objects)).unwrap_err();
    assert_ne!(error, 0);
}
