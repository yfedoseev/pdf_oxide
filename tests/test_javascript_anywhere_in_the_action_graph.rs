//! JavaScript is found, and removed, wherever an action can carry it.
//!
//! Actions attach to the catalog (`/OpenAction`, `/AA`), to pages (`/AA`), to
//! annotations (`/A`, `/AA`), to form fields (`/AA`) and to outline items
//! (`/A`), and every action may chain further actions through `/Next`, a
//! dictionary or an array (ISO 32000-1:2008 §12.6.2). PDF/A forbids JavaScript
//! actions (ISO 19005-2 §6.6.1). The validators looked only at
//! `/Names/JavaScript` and a catalog `/OpenAction` that was itself JavaScript,
//! and the converter added the catalog and page `/AA`: JavaScript on a link, a
//! field, an outline item or behind a `/Next` passed validation and survived
//! conversion, which then reported the document compliant.

use pdf_oxide::compliance::{
    convert_to_pdf_a, validate_pdf_a, validate_pdf_x, ErrorCode, PdfALevel, PdfXLevel, XErrorCode,
};
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

const JS: &str = "<< /S /JavaScript /JS (app.alert\\(1\\)) >>";

/// Objects 1–3 are the catalog, the page tree and the one page; `extra` are
/// numbered from 4.
fn pdf(catalog_extra: &str, page_extra: &str, extra: &[String]) -> Vec<u8> {
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {page_extra} >>"),
    ];
    objects.extend_from_slice(extra);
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

/// One document per place JavaScript can hide.
fn cases() -> Vec<(&'static str, Vec<u8>)> {
    let link =
        |action: &str| format!("<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /A {action} >>");
    vec![
        ("link annotation /A", pdf("", "/Annots [4 0 R]", &[link(JS)])),
        ("inline annotation /A", pdf("", &format!("/Annots [{}]", link(JS)), &[])),
        (
            "annotation /AA",
            pdf(
                "",
                "/Annots [4 0 R]",
                &[format!(
                    "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /AA << /E {JS} >> >>"
                )],
            ),
        ),
        (
            "form field /AA",
            pdf(
                "/AcroForm << /Fields [4 0 R] >>",
                "/Annots [5 0 R]",
                &[
                    format!("<< /FT /Tx /T (f) /AA << /K {JS} >> /Kids [5 0 R] >>"),
                    "<< /Type /Annot /Subtype /Widget /Parent 4 0 R /Rect [0 0 10 10] /P 3 0 R >>"
                        .to_string(),
                ],
            ),
        ),
        (
            "outline item /A",
            pdf(
                "/Outlines 4 0 R",
                "",
                &[
                    "<< /Type /Outlines /First 5 0 R /Last 5 0 R /Count 1 >>".to_string(),
                    format!("<< /Title (t) /Parent 4 0 R /A {JS} >>"),
                ],
            ),
        ),
        (
            "/Next dictionary after /OpenAction",
            pdf(&format!("/OpenAction << /S /GoTo /D [3 0 R /Fit] /Next {JS} >>"), "", &[]),
        ),
        (
            "/Next array after a link",
            pdf(
                "",
                "/Annots [4 0 R]",
                &[link(&format!(
                    "<< /S /URI /URI (https://example.com) /Next [{JS}] >>"
                ))],
            ),
        ),
    ]
}

/// Whether any object in the file is, or holds, an action of type `kind`.
fn holds_action(doc: &PdfDocument, kind: &str) -> bool {
    fn walk(o: &Object, kind: &str) -> bool {
        match o {
            Object::Dictionary(d) => {
                d.get("S").and_then(|s| s.as_name()) == Some(kind)
                    || d.values().any(|v| walk(v, kind))
            },
            Object::Array(a) => a.iter().any(|v| walk(v, kind)),
            Object::Stream { dict, .. } => walk(&Object::Dictionary(dict.clone()), kind),
            _ => false,
        }
    }
    let size = doc
        .trailer()
        .as_dict()
        .and_then(|d| d.get("Size"))
        .and_then(|s| s.as_integer())
        .unwrap_or(0) as u32;
    (1..size).any(|id| {
        doc.load_object(pdf_oxide::object::ObjectRef::new(id, 0))
            .is_ok_and(|o| walk(&o, kind))
    })
}

#[test]
fn test_pdf_a_validation_finds_javascript_wherever_it_is_attached() {
    let mut missed = Vec::new();
    for (name, bytes) in cases() {
        let doc = PdfDocument::from_bytes(bytes).unwrap();
        let result = validate_pdf_a(&doc, PdfALevel::A2b).unwrap();
        if !result
            .errors
            .iter()
            .any(|e| e.code == ErrorCode::JavaScriptNotAllowed)
        {
            missed.push(name);
        }
    }
    assert!(missed.is_empty(), "JavaScript not reported: {missed:?}");
}

#[test]
fn test_pdf_a_conversion_removes_javascript_wherever_it_is_attached() {
    let mut survived = Vec::new();
    for (name, bytes) in cases() {
        let mut doc = PdfDocument::from_bytes(bytes).unwrap();
        convert_to_pdf_a(&mut doc, PdfALevel::A2b).unwrap();
        if holds_action(&doc, "JavaScript") {
            survived.push(name);
        }
    }
    assert!(survived.is_empty(), "JavaScript survived conversion: {survived:?}");
}

#[test]
fn test_pdf_x_validation_finds_javascript_wherever_it_is_attached() {
    let mut missed = Vec::new();
    for (name, bytes) in cases() {
        let doc = PdfDocument::from_bytes(bytes).unwrap();
        let result = validate_pdf_x(&doc, PdfXLevel::X4).unwrap();
        if !result
            .errors
            .iter()
            .any(|e| e.code == XErrorCode::JavaScriptNotAllowed)
        {
            missed.push(name);
        }
    }
    assert!(missed.is_empty(), "JavaScript not reported: {missed:?}");
}

/// **The control.** A link whose action is not JavaScript keeps it.
#[test]
fn test_a_link_that_is_not_javascript_keeps_its_action() {
    let bytes = pdf(
        "",
        "/Annots [4 0 R]",
        &["<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /A << /S /URI /URI (https://example.com) >> >>"
            .to_string()],
    );
    let mut doc = PdfDocument::from_bytes(bytes).unwrap();
    convert_to_pdf_a(&mut doc, PdfALevel::A2b).unwrap();
    assert!(holds_action(&doc, "URI"), "the URI action was removed");
}
