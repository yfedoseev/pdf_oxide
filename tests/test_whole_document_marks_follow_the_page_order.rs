//! Whole-document flatten and redaction marks reach every remaining page.
//!
//! The editor keys its per-page marks by source page while callers index
//! pages in output order. `flatten_all_annotations`, `flatten_forms` and
//! `apply_all_redactions` marked output indices as if they were source
//! indices, so after a page was removed the last remaining page went
//! unmarked: its `/Redact` annotations were never applied.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// Three pages each showing `Page N`; the third also shows `Confidential`,
/// covered by a `/Redact` annotation.
fn pdf() -> Vec<u8> {
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".into(),
    ];
    for (n, extra) in [(1, ""), (2, ""), (3, " /Annots [10 0 R]")] {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents {} 0 R \
             /Resources << /Font << /F1 9 0 R >> >>{extra} >>",
            5 + n
        ));
    }
    for n in 1..=3 {
        let mut content = format!("BT /F1 12 Tf 20 250 Td (Page {n}) Tj ET");
        if n == 3 {
            content.push_str(" BT /F1 12 Tf 20 100 Td (Confidential) Tj ET");
        }
        objects.push(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()));
    }
    objects.push("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".into());
    objects.push("<< /Type /Annot /Subtype /Redact /Rect [15 90 200 120] >>".into());
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

fn editor_without_first_page() -> DocumentEditor {
    let mut editor = DocumentEditor::from_bytes(pdf()).unwrap();
    editor.remove_page(0).unwrap();
    editor
}

#[test]
fn test_all_pages_marks_cover_the_remaining_pages() {
    let mut editor = editor_without_first_page();
    editor.flatten_all_annotations().unwrap();
    editor.flatten_forms().unwrap();
    editor.apply_all_redactions().unwrap();
    for page in 0..2 {
        assert!(editor.is_page_marked_for_flatten(page), "flatten, page {page}");
        assert!(editor.is_page_marked_for_form_flatten(page), "form flatten, page {page}");
        assert!(editor.is_page_marked_for_redaction(page), "redaction, page {page}");
    }
}

#[test]
fn test_apply_all_redactions_redacts_the_last_page_after_a_removal() {
    let mut editor = editor_without_first_page();
    editor.apply_all_redactions().unwrap();
    editor
        .apply_redactions_destructive(pdf_oxide::redaction::RedactionOptions::default())
        .unwrap();
    let saved = editor.save_to_bytes().unwrap();
    let doc = PdfDocument::from_bytes(saved).unwrap();
    assert_eq!(doc.page_count().unwrap(), 2);
    let text = doc.extract_text(1).unwrap();
    assert!(text.contains("Page 3"), "{text:?}");
    assert!(!text.contains("Confidential"), "{text:?}");
}
