//! PDF/UA validation checks how a table's header cells are tied to its data.
//!
//! ISO 14289-1 §7.5 (Matterhorn Protocol 15-003 and 15-005): in a table that
//! does not associate cells through `/Headers` and `/ID`, every `TH` carries a
//! `/Scope` attribute; in one that does, every ID a `/Headers` names belongs to
//! a header cell. The check asked only whether some `TH` existed anywhere
//! beneath the table, and never read the attributes.

use pdf_oxide::compliance::{validate_pdf_ua, PdfUaLevel, UaErrorCode};
use pdf_oxide::PdfDocument;

/// A tagged document holding one two-cell table: a header cell with
/// `th_extra` entries and a data cell with `td_extra` entries.
fn table(th_extra: &str, td_extra: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /Lang (en) \
         /StructTreeRoot 5 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /StructParents 0 >>"
            .to_string(),
        "<< /Length 0 >>\nstream\n\nendstream".to_string(),
        "<< /Type /StructTreeRoot /K [6 0 R] >>".to_string(),
        "<< /Type /StructElem /S /Table /P 5 0 R /K [7 0 R] >>".to_string(),
        "<< /Type /StructElem /S /TR /P 6 0 R /K [8 0 R 9 0 R] >>".to_string(),
        format!("<< /Type /StructElem /S /TH /P 7 0 R /Pg 3 0 R /K 0 {th_extra} >>"),
        format!("<< /Type /StructElem /S /TD /P 7 0 R /Pg 3 0 R /K 1 {td_extra} >>"),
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

fn table_errors(pdf: Vec<u8>) -> Vec<UaErrorCode> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    validate_pdf_ua(&doc, PdfUaLevel::Ua1)
        .expect("validate")
        .errors
        .into_iter()
        .map(|e| e.code)
        .filter(|c| {
            matches!(c, UaErrorCode::TableScopeMissing | UaErrorCode::TableHeadersNotAssociated)
        })
        .collect()
}

#[test]
fn test_a_header_without_scope_or_association_is_an_error() {
    assert_eq!(table_errors(table("", "")), [UaErrorCode::TableScopeMissing]);
}

#[test]
fn test_a_header_with_scope_passes() {
    assert_eq!(table_errors(table("/A << /O /Table /Scope /Column >>", "")), []);
}

#[test]
fn test_headers_naming_the_header_cell_pass() {
    assert_eq!(table_errors(table("/ID (h1)", "/A << /O /Table /Headers [(h1)] >>")), []);
}

#[test]
fn test_headers_naming_no_header_cell_are_an_error() {
    assert_eq!(
        table_errors(table("/ID (h1)", "/A [<< /O /Table /Headers [(h9)] >> 0]")),
        [UaErrorCode::TableHeadersNotAssociated]
    );
}
