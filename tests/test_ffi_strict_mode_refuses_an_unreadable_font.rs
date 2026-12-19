//! The C ABI can open a document in strict mode, where a page whose font
//! cannot be built is refused with a parse error naming the font, instead of
//! being extracted with substitute metrics.

use pdf_oxide::ffi::*;
use std::ffi::CStr;

/// A page using `/F1` (a sound font) and `/F2`, an object that is no font.
fn page_with_unreadable_font() -> Vec<u8> {
    let bodies = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        {
            let content =
                "BT /F1 12 Tf 20 150 Td (Sound text) Tj /F2 12 Tf 0 -20 Td (Other text) Tj ET";
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
        },
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "[ 1 2 3 ]".to_string(),
    ];
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        offsets.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n{}\nendobj\n", i + 1, body).as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", bodies.len() + 1).as_bytes(),
    );
    for off in &offsets {
        buf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            bodies.len() + 1
        )
        .as_bytes(),
    );
    buf
}

fn open() -> *mut pdf_oxide::PdfDocument {
    let bytes = page_with_unreadable_font();
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null(), "open: {err}");
    doc
}

fn text(doc: *mut pdf_oxide::PdfDocument) -> (Option<String>, i32) {
    let mut err = -1;
    let ptr = pdf_document_extract_text(doc, 0, &mut err);
    if ptr.is_null() {
        return (None, err);
    }
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    free_string(ptr);
    (Some(s), err)
}

#[test]
fn test_strict_mode_refuses_a_page_whose_font_cannot_be_built() {
    let doc = open();
    // Read once leniently first, so the strict switch must not serve a
    // result cached before it.
    let (lenient, _) = text(doc);
    assert!(lenient.expect("lenient text").contains("Sound text"));

    let mut err = -1;
    assert!(pdf_document_set_strict(doc, true, &mut err));
    assert_eq!(err, 0);
    let (refused, refused_err) = text(doc);
    assert!(refused.is_none(), "strict mode returned text: {refused:?}");
    assert_eq!(refused_err, 3, "a resource the document cannot read is a parse error");
    let ptr = pdf_oxide_last_error_message();
    assert!(!ptr.is_null());
    let message = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    free_string(ptr);
    assert!(message.contains("F2"), "the reason names the font: {message}");

    assert!(pdf_document_set_strict(doc, false, &mut err));
    assert!(text(doc).0.expect("lenient again").contains("Sound text"));
    pdf_document_free(doc);
}

#[test]
fn test_setting_strict_mode_on_a_null_document_is_an_error() {
    let mut err = -1;
    assert!(!pdf_document_set_strict(std::ptr::null_mut(), true, &mut err));
    assert_eq!(err, 1);
}
