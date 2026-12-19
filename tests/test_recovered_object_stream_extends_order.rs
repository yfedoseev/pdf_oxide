//! Recovery orders object streams by /Extends: an extension's object wins.
//!
//! ISO 32000-1 §7.5.7, Table 16: an object stream may name another with
//! /Extends, forming a collection in which the extension follows its base.
//! When the cross-reference data is damaged and object streams are read by
//! scanning, an object number defined in both was taken from whichever stream
//! came last by object number, not from the extension.

use pdf_oxide::PdfDocument;

/// An uncompressed object stream holding `objects` (number, body).
fn object_stream(number: u32, extends: Option<u32>, objects: &[(u32, &str)]) -> String {
    let mut header = String::new();
    let mut body = String::new();
    for (num, obj) in objects {
        header += &format!("{num} {} ", body.len());
        body += obj;
        body += " ";
    }
    let first = header.len();
    let data = format!("{header}{body}");
    let extends = extends
        .map(|e| format!("/Extends {e} 0 R "))
        .unwrap_or_default();
    format!(
        "{number} 0 obj\n<< /Type /ObjStm /N {} /First {first} {extends}/Length {} >>\nstream\n{data}\nendstream\nendobj\n",
        objects.len(),
        data.len()
    )
}

/// The catalog, page tree and page 3 live only in object streams; stream 10
/// extends stream 11, and each defines page 3, the extension's 300 pt wide.
/// The cross-reference data is unusable.
fn pdf() -> Vec<u8> {
    let content = "0 g 0 0 10 10 re f";
    let mut s = String::from("%PDF-1.7\n");
    s += &object_stream(
        10,
        Some(11),
        &[(3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 20 0 R >>")],
    );
    s += &object_stream(
        11,
        None,
        &[
            (1, "<< /Type /Catalog /Pages 2 0 R >>"),
            (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            (3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 20 0 R >>"),
        ],
    );
    s += &format!(
        "20 0 obj\n<< /Length {} >>\nstream\n{content}\nendstream\nendobj\n",
        content.len()
    );
    s += "startxref\n999999\n%%EOF\n";
    s.into_bytes()
}

#[test]
fn test_the_extensions_object_wins() {
    let doc = PdfDocument::from_bytes(pdf()).expect("recovers");
    let (x0, _y0, x1, _y1) = doc.get_page_media_box(0).expect("page 0");
    assert_eq!(x1 - x0, 300.0);
}
