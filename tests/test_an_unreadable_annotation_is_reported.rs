//! An annotation that cannot be read, or an `/Annots` that is no array, is
//! reported rather than dropped in silence.
//!
//! `get_annotations` skipped an entry that failed to parse and answered an
//! `/Annots` that resolved to something other than an array (ISO 32000-1
//! Table 30) with an empty list, both as `Ok`: a page of twelve links with one
//! damaged read as eleven, and a malformed container read as "no annotations".

use pdf_oxide::extractors::warnings::{drain_global_warnings, WarningCategory};
use pdf_oxide::PdfDocument;

fn page_with_annots(annots: &str, extra: &[&str]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots {annots} >>"),
    ];
    objects.extend(extra.iter().map(|s| s.to_string()));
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

fn skipped_on_page_0() -> usize {
    drain_global_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped && w.page == Some(0))
        .count()
}

#[test]
fn test_an_annotation_that_is_not_a_dictionary_is_reported() {
    let doc = PdfDocument::from_bytes(page_with_annots(
        "[4 0 R 5 0 R]",
        &[
            "<< /Type /Annot /Subtype /Text /Rect [0 0 10 10] >>",
            "(not an annotation)",
        ],
    ))
    .unwrap();
    let _ = drain_global_warnings();
    assert_eq!(doc.get_annotations(0).unwrap().len(), 1);
    assert_eq!(skipped_on_page_0(), 1, "the unreadable annotation was not reported");
}

#[test]
fn test_annots_that_is_not_an_array_is_reported() {
    let doc = PdfDocument::from_bytes(page_with_annots("4 0 R", &["42"])).unwrap();
    let _ = drain_global_warnings();
    assert!(doc.get_annotations(0).unwrap().is_empty());
    assert_eq!(skipped_on_page_0(), 1, "the malformed /Annots was not reported");
}
