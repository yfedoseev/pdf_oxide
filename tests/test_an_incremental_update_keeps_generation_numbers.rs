//! An incremental update rewrites an object at the generation it has.
//!
//! §7.5.6: an updated object keeps "the same object number and generation
//! number as before". The incremental writer serialised every modified
//! object at generation 0, so updating one that lived at generation 2 wrote
//! `3 0 obj` while every reference to it still said `3 2 R`.

use pdf_oxide::editor::{DocumentEditor, FormFieldValue, SaveOptions};

/// A one-page form whose text field is `5 2 obj`.
fn field_at_generation_2() -> Vec<u8> {
    let objects = [
        (
            "1 0",
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 2 R] >> >>".to_string(),
        ),
        ("2 0", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string()),
        (
            "3 0",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [5 2 R] >>".to_string(),
        ),
        ("4 0", "<< /Producer (test) >>".to_string()),
        (
            "5 2",
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /V (old) \
             /Rect [72 700 300 720] /P 3 0 R >>"
                .to_string(),
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (id, body) in &objects {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{id} obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for (i, off) in offsets.iter().enumerate() {
        let gen = if i == 4 { 2 } else { 0 };
        pdf.extend_from_slice(format!("{off:010} {gen:05} n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

#[test]
fn test_an_updated_object_keeps_its_generation() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("in.pdf");
    let source = field_at_generation_2();
    std::fs::write(&input, &source).unwrap();
    let mut editor = DocumentEditor::open(&input).unwrap();
    editor
        .set_form_field_value("name", FormFieldValue::Text("new".to_string()))
        .unwrap();
    let output = dir.path().join("out.pdf");
    editor
        .save_with_options(&output, SaveOptions::incremental())
        .unwrap();

    let saved = std::fs::read(&output).unwrap();
    let update = String::from_utf8_lossy(&saved[source.len()..]).into_owned();
    assert!(
        update.contains("5 2 obj"),
        "the field was rewritten at another generation:\n{update}"
    );
    let mut reopened = DocumentEditor::open(&output).unwrap();
    assert_eq!(
        reopened.get_form_field_value("name").unwrap(),
        Some(FormFieldValue::Text("new".to_string()))
    );
}
