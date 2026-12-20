//! An object whose body in the file cannot be parsed is read from the copy an
//! object stream holds, whichever object is asked for first.
//!
//! A page whose own definition is cut short in the file, while an object
//! stream still holds a whole copy of it, was read as a null by the first
//! reader and as the whole page once anything had touched the object stream
//! (the sweep that recovers its members ran then and not before). A document
//! read twice, or read and then saved, disagreed with itself about whether the
//! page was there.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// No cross-reference table, so the objects are found by scanning: the last
/// `3 0 obj` in the file is the cut-short one, and the whole page is only in
/// the object stream.
fn pdf() -> Vec<u8> {
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] \
                /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>";
    let font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
    let header = format!("3 0 4 {} ", page.len() + 1);
    let body = format!("{header}{page} {font}");
    let content = "BT /F1 24 Tf 20 150 Td (Packed) Tj ET";

    let mut out = String::new();
    out.push_str("%PDF-1.5\n");
    out.push_str("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    out.push_str("2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    out.push_str(&format!(
        "5 0 obj\n<< /Length {} >>\nstream\n{content}\nendstream\nendobj\n",
        content.len()
    ));
    out.push_str(&format!(
        "6 0 obj\n<< /Type /ObjStm /N 2 /First {} /Length {} >>\nstream\n{body}\nendstream\nendobj\n",
        header.len(),
        body.len()
    ));
    // The definition in force is cut short.
    out.push_str("3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Ann n\nendobj\n");
    out.push_str("trailer\n<< /Root 1 0 R /Size 7 >>\n%%EOF\n");
    out.into_bytes()
}

#[test]
fn test_a_corrupt_page_body_is_read_from_its_object_stream_copy_on_the_first_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1);
    assert_eq!(doc.extract_text(0).unwrap().trim(), "Packed");
}

#[test]
fn test_a_saved_document_reads_the_page_the_original_reads() {
    let original = PdfDocument::from_bytes(pdf()).unwrap();
    let before = original.extract_text(0).map(|t| t.trim().to_string());

    let mut editor = DocumentEditor::from_bytes(pdf()).unwrap();
    let saved = editor.save_to_bytes().unwrap();
    let after = PdfDocument::from_bytes(saved)
        .unwrap()
        .extract_text(0)
        .map(|t| t.trim().to_string());

    assert_eq!(before.is_ok(), after.is_ok(), "{before:?} before saving, {after:?} after");
    assert_eq!(before.unwrap(), after.unwrap());
}
