//! PDF/A validation reads the pages' annotations.
//!
//! `validate_annotations` was a stub: it warned that it had checked nothing
//! and never read a page. ISO 19005-2 §6.3.1–6.3.3 (and 19005-1 §6.5.2–6.5.3)
//! forbid some annotation types, require the Print flag and forbid the Hidden,
//! Invisible and NoView flags, and — from PDF/A-2 — require an appearance
//! stream on every annotation but a Popup, a Link or one of zero area.

use pdf_oxide::compliance::{ErrorCode, PdfALevel, PdfAValidator};
use pdf_oxide::PdfDocument;

/// A one-page document whose only annotation is `annot`.
fn page_with(annot: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>".to_string(),
        annot.to_string(),
        "<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length 0 >>\nstream\n\nendstream"
            .to_string(),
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

/// The annotation errors PDF/A-2b validation raises, and whether the old
/// stub warning appeared.
fn annotation_errors(annot: &str) -> (Vec<ErrorCode>, bool) {
    let doc = PdfDocument::from_bytes(page_with(annot)).expect("open");
    let result = PdfAValidator::new()
        .validate(&doc, PdfALevel::A2b)
        .expect("validate");
    let errors = result
        .errors
        .iter()
        .map(|e| e.code)
        .filter(|c| {
            matches!(
                c,
                ErrorCode::InvalidAnnotation
                    | ErrorCode::MissingAppearanceStream
                    | ErrorCode::LaunchActionNotAllowed
            )
        })
        .collect();
    let stub = result
        .warnings
        .iter()
        .any(|w| w.message.contains("requires page-level access"));
    (errors, stub)
}

const AP: &str = "/AP << /N 5 0 R >>";

#[test]
fn test_a_proper_annotation_passes() {
    let annot = format!("<< /Type /Annot /Subtype /Square /Rect [0 0 10 10] /F 4 {AP} >>");
    assert_eq!(annotation_errors(&annot), (vec![], false));
}

#[test]
fn test_an_annotation_without_the_print_flag_is_an_error() {
    let annot = format!("<< /Type /Annot /Subtype /Square /Rect [0 0 10 10] {AP} >>");
    assert_eq!(annotation_errors(&annot).0, [ErrorCode::InvalidAnnotation]);
}

#[test]
fn test_a_hidden_annotation_is_an_error() {
    let annot = format!("<< /Type /Annot /Subtype /Square /Rect [0 0 10 10] /F 6 {AP} >>");
    assert_eq!(annotation_errors(&annot).0, [ErrorCode::InvalidAnnotation]);
}

#[test]
fn test_an_annotation_without_an_appearance_is_an_error() {
    let annot = "<< /Type /Annot /Subtype /Square /Rect [0 0 10 10] /F 4 >>";
    assert_eq!(annotation_errors(annot).0, [ErrorCode::MissingAppearanceStream]);
}

#[test]
fn test_a_link_needs_no_appearance() {
    let annot = "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /F 4 >>";
    assert_eq!(annotation_errors(annot).0, []);
}

#[test]
fn test_a_forbidden_annotation_type_is_an_error() {
    let annot = format!("<< /Type /Annot /Subtype /Sound /Rect [0 0 10 10] /F 4 {AP} >>");
    assert_eq!(annotation_errors(&annot).0, [ErrorCode::InvalidAnnotation]);
}

#[test]
fn test_a_launch_action_is_an_error() {
    let annot = format!(
        "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /F 4 \
         /A << /S /Launch /F (app.exe) >> {AP} >>"
    );
    assert_eq!(annotation_errors(&annot).0, [ErrorCode::LaunchActionNotAllowed]);
}
