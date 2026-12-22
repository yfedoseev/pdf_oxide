use super::*;
use crate::geometry::Rect;
use crate::writer::form_fields::{CheckboxWidget, TextFieldWidget};
use crate::xfa::{XfaField, XfaFieldType, XfaForm};

#[test]
fn test_add_converted_text_field() {
    let widget = TextFieldWidget::new("test", Rect::new(0.0, 0.0, 100.0, 20.0));
    let field = ConvertedField::Text(widget);

    let mut writer = PdfWriter::new();
    let mut page = writer.add_page(612.0, 792.0);

    // This should not panic
    add_converted_field(&mut page, &field);
}

#[test]
fn test_add_converted_checkbox() {
    let widget = CheckboxWidget::new("check", Rect::new(0.0, 0.0, 20.0, 20.0));
    let field = ConvertedField::Checkbox(widget);

    let mut writer = PdfWriter::new();
    let mut page = writer.add_page(612.0, 792.0);

    add_converted_field(&mut page, &field);
}

#[test]
fn test_add_converted_page() {
    let text_widget = TextFieldWidget::new("name", Rect::new(72.0, 700.0, 200.0, 20.0));
    let checkbox_widget = CheckboxWidget::new("agree", Rect::new(72.0, 650.0, 20.0, 20.0));

    let converted_page = ConvertedPage {
        index: 0,
        width: 612.0,
        height: 792.0,
        fields: vec![
            ConvertedField::Text(text_widget),
            ConvertedField::Checkbox(checkbox_widget),
        ],
        captions: vec![(Rect::new(72.0, 720.0, 100.0, 14.0), "Name:".to_string())],
    };

    let mut writer = PdfWriter::new();
    let mut page = writer.add_page(612.0, 792.0);

    add_converted_page(&mut page, &converted_page);
}

#[test]
fn test_convert_xfa_form_to_pdf() {
    // Create a simple XFA form
    let mut form = XfaForm {
        name: Some("Test Form".to_string()),
        ..Default::default()
    };

    let mut field1 = XfaField::new("firstName", "form.firstName[0]");
    field1.field_type = XfaFieldType::Text;

    let mut field2 = XfaField::new("agree", "form.agree[0]");
    field2.field_type = XfaFieldType::Checkbox;

    form.fields.push(field1);
    form.fields.push(field2);

    // Convert
    let converter = XfaConverter::new();
    let result = converter.convert(&form).unwrap();

    // Build document using PdfWriter
    let mut writer = PdfWriter::new();

    for converted_page in &result.pages {
        let mut page = writer.add_page(converted_page.width, converted_page.height);
        add_converted_page(&mut page, converted_page);
    }

    // Should be able to finish without error
    let pdf_bytes = writer.finish().unwrap();
    assert!(!pdf_bytes.is_empty());

    // Verify structure
    assert_eq!(result.pages.len(), 1);
    assert_eq!(result.field_count, 2);
}
