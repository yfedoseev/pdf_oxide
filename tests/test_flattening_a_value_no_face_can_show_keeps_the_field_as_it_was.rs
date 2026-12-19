//! A field value whose characters neither the field's font nor any bundled
//! face can show is not baked as `?` (ISO 32000-1 §12.7.3.3): the field keeps
//! the appearance it had and the save reports why.

use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::{DocumentEditor, FormFieldValue};
use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::form_fields::TextFieldWidget;
use pdf_oxide::writer::PdfWriter;

fn a_form_with_one_text_field() -> Vec<u8> {
    let mut w = PdfWriter::new();
    w.add_page(612.0, 792.0)
        .add_text_field(TextFieldWidget::new("name", Rect::new(50.0, 700.0, 200.0, 24.0)));
    w.finish().expect("write")
}

fn flatten_with(value: &str) -> (Vec<String>, String) {
    let doc = PdfDocument::from_bytes(a_form_with_one_text_field()).expect("open");
    let mut ed = DocumentEditor::from_document(doc).expect("editor");
    ed.set_form_field_value("name", FormFieldValue::Text(value.into()))
        .expect("fill");
    ed.flatten_forms().expect("flatten");
    let bytes = ed.save_to_bytes().expect("save");
    let warnings = ed.flatten_warnings().to_vec();
    let doc = PdfDocument::from_bytes(bytes).expect("reopen");
    (warnings, doc.extract_text(0).unwrap_or_default())
}

/// Without a bundled face, the Han value cannot be shown: no `?` is baked and
/// the reason is reported.
#[cfg(not(feature = "cjk-form-fonts"))]
#[test]
fn test_a_value_without_a_covering_face_is_reported_not_baked_as_question_marks() {
    let (warnings, text) = flatten_with("\u{6771}\u{4eac}");
    assert!(!text.contains('?'), "baked a stand-in: {text:?}");
    assert!(warnings.iter().any(|w| w.contains("U+4EAC")), "no report: {warnings:?}");
}

/// A guard: a character past Latin-1 that WinAnsi has a code for is shown by
/// the field's own font, so the value is baked with no report.
#[cfg(not(feature = "cjk-form-fonts"))]
#[test]
fn test_a_winansi_character_past_latin_one_is_still_baked() {
    let (warnings, text) = flatten_with("5 \u{20ac}");
    assert!(warnings.is_empty(), "{warnings:?}");
    assert!(text.contains("5 \u{20ac}"), "the euro sign is baked: {text:?}");
}

/// A value the field's own font can show is unaffected.
#[test]
fn test_a_latin_value_is_still_baked() {
    let (warnings, text) = flatten_with("PLAINVALUE");
    assert!(text.contains("PLAINVALUE"), "{text:?}");
    assert!(warnings.is_empty(), "{warnings:?}");
}
