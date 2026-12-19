//! PDF/A-1 validation checks the file's version and structure, and conversion
//! to PDF/A-1 writes a PDF 1.4 file.
//!
//! ISO 19005-1 §6.1.2 makes a PDF/A-1 file a PDF 1.4 file: its header says
//! %PDF-1.4 or lower, its catalog names no later `/Version`, and it uses none
//! of the later file structures — object streams and cross-reference streams
//! (PDF 1.5). Nothing checked any of it, and the converter kept the source's
//! header: a PDF 1.7 file converted to "A-1b" with a %PDF-1.7 header.

use pdf_oxide::compliance::{convert_to_pdf_a, ErrorCode, PdfALevel, PdfAValidator};
use pdf_oxide::PdfDocument;

fn document(header: &str, catalog_extra: &str) -> Vec<u8> {
    let objects = [
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_string(),
    ];
    let mut pdf = format!("%PDF-{header}\n").into_bytes();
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

fn structure_errors(pdf: Vec<u8>, level: PdfALevel) -> usize {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    PdfAValidator::new()
        .validate(&doc, level)
        .expect("validate")
        .errors
        .iter()
        .filter(|e| e.code == ErrorCode::FileStructureNotAllowed)
        .count()
}

#[test]
fn test_a_pdf17_header_is_not_pdfa1() {
    assert_eq!(structure_errors(document("1.7", ""), PdfALevel::A1b), 1);
    // **The control.** PDF/A-2 is based on PDF 1.7.
    assert_eq!(structure_errors(document("1.7", ""), PdfALevel::A2b), 0);
}

#[test]
fn test_a_later_catalog_version_is_not_pdfa1() {
    assert_eq!(structure_errors(document("1.4", "/Version /1.6"), PdfALevel::A1b), 1);
    assert_eq!(structure_errors(document("1.4", ""), PdfALevel::A1b), 0);
}

#[test]
fn test_conversion_to_pdfa1_writes_a_pdf14_file() {
    let mut doc = PdfDocument::from_bytes(document("1.7", "/Version /1.7")).expect("open");
    convert_to_pdf_a(&mut doc, PdfALevel::A1b).expect("convert");
    assert_eq!(doc.version(), (1, 4));
    let doc = PdfDocument::from_bytes(doc.source_bytes().expect("source bytes")).expect("re-open");
    assert_eq!(
        PdfAValidator::new()
            .validate(&doc, PdfALevel::A1b)
            .expect("validate")
            .errors
            .iter()
            .filter(|e| e.code == ErrorCode::FileStructureNotAllowed)
            .count(),
        0
    );
}
