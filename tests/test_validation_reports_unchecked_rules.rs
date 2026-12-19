//! A validator that does not check every rule of a level does not call a
//! document compliant.
//!
//! The PDF/A, PDF/X and PDF/UA validators declare rules they never evaluate.
//! A document that passed the rest was reported compliant: an open question
//! turned into a false assurance. A validation now reports the rules it did
//! not check, and its status is `Incomplete`, not `Compliant`, while there are
//! any; `is_compliant` is true only for `Compliant`.

use pdf_oxide::compliance::{
    convert_to_pdf_a, validate_pdf_ua, validate_pdf_x, ComplianceStatus, PdfALevel, PdfUaLevel,
    PdfXLevel, PDFA_UNCHECKED_RULES,
};
use pdf_oxide::PdfDocument;

/// One page with a filled rectangle and no fonts, so the rules the validator
/// checks can all pass after conversion.
fn simple_pdf() -> Vec<u8> {
    let content = "0 0 1 rg 10 10 50 50 re f\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R /Resources << >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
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

#[test]
fn test_a_pdfa_conversion_that_passes_every_check_is_incomplete() {
    // Every declared PDF/A rule is checked, but clauses of the standard
    // remain that no check covers; they are listed by clause and keep the
    // verdict open.
    let mut doc = PdfDocument::from_bytes(simple_pdf()).unwrap();
    let result = convert_to_pdf_a(&mut doc, PdfALevel::A2b).unwrap();
    let v = &result.validation;
    assert!(v.errors.is_empty(), "the checked rules pass: {:?}", v.errors);
    assert!(result.success, "nothing a check can see is wrong");
    assert!(PDFA_UNCHECKED_RULES.is_empty());
    assert!(v
        .unchecked_rules
        .iter()
        .any(|c| c.starts_with("ISO 19005-2 §6.2.5")));
    assert_eq!(v.status, ComplianceStatus::Incomplete);
    assert!(!v.is_compliant);
}

#[test]
fn test_pdfx_and_pdfua_report_their_unchecked_rules() {
    let doc = PdfDocument::from_bytes(simple_pdf()).unwrap();
    let x = validate_pdf_x(&doc, PdfXLevel::X4).unwrap();
    assert!(x
        .unchecked_rules
        .iter()
        .any(|r| r == "EmbeddedFileNotAllowed"));
    assert_ne!(x.status, ComplianceStatus::Compliant);
    assert!(!x.is_compliant);

    let ua = validate_pdf_ua(&doc, PdfUaLevel::Ua1).unwrap();
    assert!(ua
        .unchecked_rules
        .iter()
        .any(|r| r == "InsufficientContrast"));
    assert_ne!(ua.status, ComplianceStatus::Compliant);
    assert!(!ua.is_compliant);
}
