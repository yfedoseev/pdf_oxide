//! A page `extract_all_text` cannot read is reported, not dropped in silence.
//!
//! `extract_all_text` joins every page's text and skipped a page whose
//! extraction failed with only a log line, returning `Ok`: a caller could not
//! tell the text was incomplete. The skipped page is now a structured
//! `ContentSkipped` warning naming its index; the pages that read are kept.

use pdf_oxide::extractors::warnings::{drain_global_warnings, WarningCategory};
use pdf_oxide::PdfDocument;

/// Root `/Kids [3 0 R 99 0 R 4 0 R] /Count 3`: object 99 does not exist.
fn tree_with_a_dangling_kid() -> Vec<u8> {
    let page = |text: &str, contents: u32| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {contents} 0 R \
             /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >> % {text}"
        )
    };
    let stream = |text: &str| {
        let content = format!("BT /F1 12 Tf 72 700 Td ({text}) Tj ET");
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 99 0 R 4 0 R] /Count 3 >>".to_string(),
        page("Alpha", 5),
        page("Beta", 6),
        stream("Alpha page"),
        stream("Beta page"),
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

#[test]
fn test_an_unreadable_page_is_reported_with_its_index() {
    let doc = PdfDocument::from_bytes(tree_with_a_dangling_kid()).unwrap();
    let _ = drain_global_warnings();
    let text = doc.extract_all_text().expect("the readable pages");
    assert!(text.contains("Alpha") && text.contains("Beta"), "{text:?}");
    let skipped: Vec<_> = drain_global_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped && w.page == Some(1))
        .collect();
    assert!(!skipped.is_empty(), "page 1 was dropped without a warning");
}
