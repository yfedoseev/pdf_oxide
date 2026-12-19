//! Objects numbered at or above the trailer's `/Size` are read, and the
//! document says so.
//!
//! ISO 32000-1 Table 15 says an object in a cross-reference section numbered
//! at or above `/Size` "shall be ignored and defined to be missing". Producers
//! get `/Size` wrong often enough — 119 of 3,246 files in the release corpus,
//! pdf.js's regression files among them, which every viewer displays — that
//! obeying it would erase text readers show. They are read; a document that
//! needs them raises a `SpecViolation` warning.

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

/// Four objects and their xref entries, under a trailer that says `/Size 3`.
fn undersized() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (Beyond the size) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_objects_beyond_size_are_read_and_the_document_says_so() {
    let doc = PdfDocument::from_bytes(undersized()).unwrap();
    assert!(doc.extract_text(0).unwrap().contains("Beyond the size"));
    let reported = doc
        .structured_warnings()
        .into_iter()
        .any(|w| w.category == WarningCategory::SpecViolation && w.message.contains("/Size"));
    assert!(reported, "objects beyond /Size were used without a word");
}
