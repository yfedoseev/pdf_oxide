//! A form field whose only widget lies under a redaction leaves the file with
//! its value, wherever the value is held (ISO 32000-1 §12.5.6.23: a redaction
//! removes all traces of the content; §12.7.3: a field's value is its `/V`).

mod common;
use common::raw_pdf::{one_page_bodies, raw_pdf, HELVETICA};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// A page with one widget, object 6, under the field object 7, whose value
/// is object 8 or `value`.
fn form(value: &str) -> Vec<u8> {
    let mut bodies = one_page_bodies(
        "/Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R]",
        "BT /F1 12 Tf 40 700 Td (Kept) Tj ET",
        HELVETICA,
        vec![
            b"<< /Type /Annot /Subtype /Widget /Rect [100 100 200 120] /Parent 7 0 R >>".to_vec(),
            format!("<< /FT /Tx /T (x) /V {value} /Kids [6 0 R] >>").into_bytes(),
            b"(field-value-mark)".to_vec(),
            b"<< /Fields [7 0 R] >>".to_vec(),
        ],
    );
    bodies[0] = b"<< /Type /Catalog /Pages 2 0 R /AcroForm 9 0 R >>".to_vec();
    raw_pdf(&bodies, 0)
}

fn holds_the_value(pdf: &[u8]) -> bool {
    pdf.windows(16).any(|w| w == b"field-value-mark")
}

#[test]
fn test_a_value_on_the_widgets_parent_field() {
    for value in ["(field-value-mark)", "8 0 R"] {
        let source = form(value);
        assert!(holds_the_value(&source));
        let mut editor = DocumentEditor::from_bytes(source).unwrap();
        editor
            .add_redaction(0, [90.0, 90.0, 210.0, 130.0], None)
            .unwrap();
        editor
            .apply_redactions_destructive(Default::default())
            .unwrap();
        let saved = editor.save_to_bytes().unwrap();
        assert!(!holds_the_value(&saved), "/V {value}");
        let doc = PdfDocument::from_bytes(saved).unwrap();
        assert!(doc.extract_text(0).unwrap().contains("Kept"));
    }
}
