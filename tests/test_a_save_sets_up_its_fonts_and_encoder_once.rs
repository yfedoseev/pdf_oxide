//! A save reads each font its fields are drawn in once, and compresses all
//! streams with one encoder.
//!
//! The font a field's `/DA` names (ISO 32000-1:2008 §12.7.3.3) was read again
//! for every field, and every stream set up an encoder, so a save of a filled
//! form took three times as long as writing it does.

#![cfg(feature = "test-support")]

mod common;

use common::form_pages::form_of_pages;
use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::extractors::forms::{FieldValue, FormExtractor};
use pdf_oxide::work::{count, reset, Work};
use pdf_oxide::writer::DocumentBuilder;
use pdf_oxide::PdfDocument;

#[test]
fn test_a_filled_form_is_saved_with_one_reading_of_its_font() {
    const FIELDS: usize = 30;
    let mut editor = DocumentEditor::from_bytes(form_of_pages(FIELDS)).expect("open");
    for n in 0..FIELDS {
        editor
            .set_form_field_value(&format!("field{n}"), FormFieldValue::Text(format!("value {n}")))
            .expect("fill");
    }
    reset();
    let options = SaveOptions {
        compress: true,
        ..SaveOptions::default()
    };
    let saved = editor.save_to_bytes_with_options(options).expect("save");
    assert_eq!(count(Work::FontDictReads), 1, "fonts read");
    assert_eq!(count(Work::CompressorSetups), 1, "encoders set up");

    // Every field has the appearance of its own value.
    let doc = PdfDocument::from_bytes(saved).expect("re-open");
    let values: Vec<_> = FormExtractor::extract_fields(&doc)
        .expect("fields")
        .into_iter()
        .map(|field| field.value)
        .collect();
    let expected: Vec<_> = (0..FIELDS)
        .map(|n| FieldValue::Text(format!("value {n}")))
        .collect();
    assert_eq!(values, expected);
    for n in [0, FIELDS - 1] {
        assert_eq!(doc.extract_text(n).expect("text").trim(), format!("Page {n}\n\n\nvalue {n}"));
    }
}

#[test]
fn test_a_built_document_is_compressed_with_one_encoder() {
    let mut builder = DocumentBuilder::new();
    for n in 0..30 {
        builder
            .letter_page()
            .font("Helvetica", 12.0)
            .at(72.0, 720.0)
            .text(&format!("Page {n}"))
            .done();
    }
    reset();
    let built = builder.build().expect("build");
    assert_eq!(count(Work::CompressorSetups), 1);
    let doc = PdfDocument::from_bytes(built).expect("re-open");
    assert_eq!(doc.extract_text(29).expect("text").trim(), "Page 29");
}
