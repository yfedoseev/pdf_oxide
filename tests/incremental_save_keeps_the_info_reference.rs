//! An incremental save keeps the document information dictionary in its
//! trailer.
//!
//! ISO 32000-1:2008 §7.5.6: the trailer of an incremental update "shall
//! contain all the entries except the Prev entry" of the previous trailer.
//! The editor wrote `/Info` into the new trailer only when the information
//! itself had been edited, so after any other edit a reader that reads the
//! last trailer found no title, author or dates.

use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn file() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [5 0 R] >>".to_string(),
        "<< /Title (Kept title) /Author (Kept author) >>".to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (note) /P 3 0 R /Rect [72 700 272 720] \
         /DA (/Helv 10 Tf 0 g) /V () >>"
            .to_string(),
    ];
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
        format!("trailer\n<< /Size {n} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

#[test]
fn test_form_fill_saved_incrementally_keeps_the_document_information() {
    let mut editor = DocumentEditor::from_bytes(file()).unwrap();
    editor
        .set_form_field_value("note", FormFieldValue::Text("Filled".into()))
        .unwrap();
    let saved = editor.save_to_bytes().unwrap();
    let info = PdfDocument::from_bytes(saved)
        .unwrap()
        .document_info()
        .unwrap();
    assert_eq!(info.title.as_deref(), Some("Kept title"));
    assert_eq!(info.author.as_deref(), Some("Kept author"));
}

#[test]
fn test_last_trailer_of_the_saved_file_names_the_info_dictionary() {
    let mut editor = DocumentEditor::from_bytes(file()).unwrap();
    editor
        .set_form_field_value("note", FormFieldValue::Text("Filled".into()))
        .unwrap();
    let saved = editor.save_to_bytes().unwrap();
    // The last trailer (or cross-reference stream dictionary) written.
    let text = String::from_utf8_lossy(&saved);
    let last = text
        .rfind("trailer")
        .or_else(|| text.rfind("/Type /XRef"))
        .unwrap();
    assert!(text[last..].contains("/Info"), "{}", &text[last..]);
}
