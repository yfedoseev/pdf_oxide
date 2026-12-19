//! Alternate presentations and presentation steps are not PDF/A.
//!
//! ISO 19005-2 §6.10 (and ISO 19005-3): the document's name dictionary shall
//! not contain an AlternatePresentations entry, and no page dictionary shall
//! contain a PresSteps entry. Neither was checked; the converter left both.

use pdf_oxide::compliance::{convert_to_pdf_a, validate_pdf_a, PdfALevel};
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;

/// Objects numbered from 1: catalog, page tree, page, then `extra`.
fn pdf(catalog_extra: &str, page_extra: &str, extra: &[&str]) -> Vec<u8> {
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {page_extra} >>"),
    ];
    objects.extend(extra.iter().map(|s| s.to_string()));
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

fn slideshow() -> Vec<u8> {
    pdf(
        "/Names << /AlternatePresentations << /Names [(show) 4 0 R] >> >>",
        "",
        &["<< /Type /SlideShow /Subtype /Embedded /Resources << /Names [] >> /StartResource (s1) >>"],
    )
}

fn pres_steps() -> Vec<u8> {
    pdf("", "/PresSteps 4 0 R", &["<< /Type /NavNode >>"])
}

fn reports(bytes: Vec<u8>, level: PdfALevel) -> bool {
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    validate_pdf_a(&doc, level)
        .unwrap()
        .errors
        .iter()
        .any(|e| e.clause.as_deref() == Some("6.10"))
}

#[test]
fn test_alternate_presentations_and_pres_steps_are_reported() {
    for level in [PdfALevel::A2b, PdfALevel::A3b] {
        assert!(reports(slideshow(), level), "AlternatePresentations at {level:?}");
        assert!(reports(pres_steps(), level), "PresSteps at {level:?}");
    }
    assert!(!reports(pdf("", "", &[]), PdfALevel::A2b));
}

/// Whether any object in the file is a dictionary holding `key`.
fn holds_key(doc: &PdfDocument, key: &str) -> bool {
    fn walk(o: &Object, key: &str) -> bool {
        match o {
            Object::Dictionary(d) => d.contains_key(key) || d.values().any(|v| walk(v, key)),
            Object::Array(a) => a.iter().any(|v| walk(v, key)),
            Object::Stream { dict, .. } => walk(&Object::Dictionary(dict.clone()), key),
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
        doc.load_object(ObjectRef::new(id, 0))
            .is_ok_and(|o| walk(&o, key))
    })
}

#[test]
fn test_conversion_removes_them() {
    for (key, bytes) in [
        ("AlternatePresentations", slideshow()),
        ("PresSteps", pres_steps()),
    ] {
        let mut doc = PdfDocument::from_bytes(bytes).unwrap();
        assert!(holds_key(&doc, key));
        convert_to_pdf_a(&mut doc, PdfALevel::A2b).unwrap();
        assert!(!holds_key(&doc, key), "{key} survived conversion");
    }
}
