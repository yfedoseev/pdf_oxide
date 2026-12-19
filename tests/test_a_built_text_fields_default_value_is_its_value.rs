//! A built text field's default value is the value it holds.
//!
//! `DocumentBuilder::text_field` documents `default_value` as "the initial text
//! shown in the field". It was written as `/DV` alone. `/DV` is the value a
//! reset-form action restores (ISO 32000-1:2008 Table 222); what the field
//! holds and shows is `/V` (Table 220), so the field read back as empty and a
//! viewer showed nothing. A checkbox's and a combo box's initial values
//! already round-tripped; the text field now writes both entries.

use pdf_oxide::extractors::forms::{FieldValue, FormExtractor};
use pdf_oxide::writer::DocumentBuilder;
use pdf_oxide::PdfDocument;

#[test]
fn test_the_default_value_reads_back_as_the_fields_value() {
    let mut builder = DocumentBuilder::new();
    builder
        .a4_page()
        .text_field("name_field", 72.0, 700.0, 200.0, 20.0, Some("Alice".into()))
        .done();
    let doc = PdfDocument::from_bytes(builder.build().expect("build")).expect("parse");
    let fields = FormExtractor::extract_fields(&doc).expect("fields");
    let field = fields
        .iter()
        .find(|f| f.name == "name_field")
        .expect("the field is there");
    assert!(
        matches!(&field.value, FieldValue::Text(t) if t == "Alice"),
        "the field holds {:?}",
        field.value
    );
}
