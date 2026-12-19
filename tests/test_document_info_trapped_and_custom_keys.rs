//! The document information dictionary is read whole, and an edit keeps it.
//!
//! Table 317 has nine standard entries, and "any other key" holds a text
//! string. /Trapped (a name: True, False or Unknown) and every custom key were
//! dropped on read, and so lost when an edit rewrote /Info.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
        "<< /Title (Old) /Trapped /True /Company (Acme) /Dept <FEFF00C9006C0061006E> >>",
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
        format!("trailer\n<< /Size {n} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    out
}

#[test]
fn test_trapped_and_custom_keys_are_read() {
    let info = PdfDocument::from_bytes(pdf())
        .unwrap()
        .document_info()
        .unwrap();
    assert_eq!(info.trapped.as_deref(), Some("True"));
    assert_eq!(info.custom.get("Company").map(String::as_str), Some("Acme"));
    assert_eq!(info.custom.get("Dept").map(String::as_str), Some("Élan"));
    assert!(!info.custom.contains_key("Title"), "standard keys are not custom");
}

#[test]
fn test_an_edit_keeps_the_keys_it_does_not_change() {
    let mut editor = DocumentEditor::from_bytes(pdf()).unwrap();
    editor.set_title("New");
    let saved = editor.save_to_bytes().unwrap();
    let info = PdfDocument::from_bytes(saved)
        .unwrap()
        .document_info()
        .unwrap();
    assert_eq!(info.title.as_deref(), Some("New"));
    assert_eq!(info.trapped.as_deref(), Some("True"));
    assert_eq!(info.custom.get("Company").map(String::as_str), Some("Acme"));
    assert_eq!(info.custom.get("Dept").map(String::as_str), Some("Élan"));
}
