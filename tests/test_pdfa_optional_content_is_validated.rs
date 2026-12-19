//! PDF/A-2 validation checks a document's optional content.
//!
//! ISO 19005-2 §6.9: in a document with `/OCProperties`, each optional
//! content configuration dictionary has a `/Name`, the names are unique, the
//! default configuration `/D` has no `/AS` entry, and every optional content
//! group appears in `/D`'s `/Order`. None of it was checked.

use pdf_oxide::compliance::{ErrorCode, PdfALevel, PdfAValidator};
use pdf_oxide::PdfDocument;

/// A one-page document with two OCGs (objects 4 and 5), whose
/// `/OCProperties` holds the configuration `d` and the list `configs`.
fn document(d: &str, configs: &str) -> Vec<u8> {
    let objects = [
        format!(
            "<< /Type /Catalog /Pages 2 0 R \
             /OCProperties << /OCGs [4 0 R 5 0 R] /D {d} {configs} >> >>"
        ),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_string(),
        "<< /Type /OCG /Name (One) >>".to_string(),
        "<< /Type /OCG /Name (Two) >>".to_string(),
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

fn optional_content_errors(pdf: Vec<u8>) -> usize {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    PdfAValidator::new()
        .validate(&doc, PdfALevel::A2b)
        .expect("validate")
        .errors
        .iter()
        .filter(|e| e.code == ErrorCode::OptionalContentIssue)
        .count()
}

const GOOD_D: &str = "<< /Name (Default) /Order [4 0 R 5 0 R] >>";

#[test]
fn test_conforming_optional_content_passes() {
    assert_eq!(optional_content_errors(document(GOOD_D, "")), 0);
}

#[test]
fn test_a_configuration_without_a_name_is_an_error() {
    assert_eq!(optional_content_errors(document("<< /Order [4 0 R 5 0 R] >>", "")), 1);
}

#[test]
fn test_duplicate_configuration_names_are_an_error() {
    let configs = "/Configs [<< /Name (Default) /Order [4 0 R 5 0 R] >>]";
    assert_eq!(optional_content_errors(document(GOOD_D, configs)), 1);
}

#[test]
fn test_an_as_entry_in_the_default_configuration_is_an_error() {
    let d = "<< /Name (Default) /Order [4 0 R 5 0 R] /AS [] >>";
    assert_eq!(optional_content_errors(document(d, "")), 1);
}

#[test]
fn test_a_group_missing_from_the_order_is_an_error() {
    let d = "<< /Name (Default) /Order [4 0 R] >>";
    assert_eq!(optional_content_errors(document(d, "")), 1);
}
