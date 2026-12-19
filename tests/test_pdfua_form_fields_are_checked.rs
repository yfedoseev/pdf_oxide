//! PDF/UA validation checks every form field's accessible name, however
//! deeply it is nested.
//!
//! ISO 14289-1 §7.18.1: a form field needs a name an assistive technology can
//! announce. A field with neither `/TU` nor `/T` was only warned about, and
//! only the fields of the top-level `/Fields` array were read — a field nested
//! under another's `/Kids` was never checked. (A kid without `/T` is a widget
//! of its parent field, §12.7.3.1, and is named by it.)

use pdf_oxide::compliance::{validate_pdf_ua, PdfUaLevel, UaErrorCode};
use pdf_oxide::PdfDocument;

/// A document whose form has a parent field (`/T (group)`) with one kid,
/// `kid`, and whose top-level fields are `top`.
fn form(top: &str, kid: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R 6 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_string(),
        "<< /T (group) /Kids [5 0 R] >>".to_string(),
        format!(
            "<< /Parent 4 0 R /FT /Tx /Type /Annot /Subtype /Widget /Rect [0 0 10 10] {kid} >>"
        ),
        format!("<< /FT /Tx /Type /Annot /Subtype /Widget /Rect [0 0 10 10] {top} >>"),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// Fields with no name at all (errors), and the fields named in a
/// missing-`/TU` warning.
fn check(pdf: Vec<u8>) -> (usize, Vec<String>) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let result = validate_pdf_ua(&doc, PdfUaLevel::Ua1).expect("validate");
    let unnamed = result
        .errors
        .iter()
        .filter(|e| e.code == UaErrorCode::FormFieldMissingName)
        .count();
    // A field named only by /T, with no /TU and no /Alt on its Form
    // element, fails ISO 14289-1 §7.18.1.
    let no_tooltip = result
        .errors
        .iter()
        .filter(|e| e.code == UaErrorCode::FormFieldMissingTooltip)
        .map(|e| e.message.clone())
        .collect();
    (unnamed, no_tooltip)
}

#[test]
fn test_a_top_level_field_without_a_name_is_an_error() {
    assert_eq!(check(form("", "/T (kid) /TU (Kid)")).0, 1);
}

#[test]
fn test_a_nested_field_is_checked() {
    let (unnamed, no_tooltip) = check(form("/TU (Top)", "/T (kid)"));
    assert_eq!(unnamed, 0);
    assert!(no_tooltip.iter().any(|m| m.contains("group.kid")), "{no_tooltip:?}");
}

#[test]
fn test_named_fields_pass() {
    assert_eq!(check(form("/TU (Top)", "/T (kid) /TU (Kid)")), (0, vec![]));
}
