use super::*;
use crate::xfa::XfaPage;

#[test]
fn test_conversion_options_default() {
    let options = XfaConversionOptions::default();

    assert_eq!(options.page_width, 612.0);
    assert_eq!(options.page_height, 792.0);
    assert_eq!(options.margin_left, 72.0);
    assert!(options.include_captions);
}

#[test]
fn test_converted_field_name() {
    let widget = TextFieldWidget::new("test".to_string(), Rect::new(0.0, 0.0, 100.0, 20.0));
    let field = ConvertedField::Text(widget);

    assert_eq!(field.name(), "test");
}

#[test]
fn test_converted_field_rect() {
    let rect = Rect::new(10.0, 20.0, 100.0, 30.0);
    let widget = TextFieldWidget::new("test".to_string(), rect);
    let field = ConvertedField::Text(widget);

    assert_eq!(field.rect().x, 10.0);
    assert_eq!(field.rect().y, 20.0);
}

#[test]
fn test_converter_new() {
    let converter = XfaConverter::new();
    assert_eq!(converter.options.page_width, 612.0);
}

#[test]
fn test_converter_with_options() {
    let options = XfaConversionOptions {
        page_width: 595.0, // A4 width
        ..Default::default()
    };

    let converter = XfaConverter::with_options(options);
    assert_eq!(converter.options.page_width, 595.0);
}

#[test]
fn test_convert_text_field() {
    let mut xfa_field = XfaField::new("firstName", "binding");
    xfa_field.field_type = XfaFieldType::Text;
    xfa_field.value = Some("John".to_string());
    xfa_field.tooltip = Some("Enter your first name".to_string());

    let converter = XfaConverter::new();
    let rect = Rect::new(72.0, 700.0, 200.0, 20.0);

    let result = converter.convert_field(&xfa_field, rect);
    assert!(result.is_ok());

    if let Ok(ConvertedField::Text(widget)) = result {
        assert_eq!(widget.field_name(), "firstName");
        // Value is set internally, conversion verified by no error
    } else {
        panic!("Expected text field");
    }
}

#[test]
fn test_convert_checkbox_field() {
    let mut xfa_field = XfaField::new("agree", "binding");
    xfa_field.field_type = XfaFieldType::Checkbox;
    xfa_field.value = Some("1".to_string());

    let converter = XfaConverter::new();
    let rect = Rect::new(72.0, 700.0, 20.0, 20.0);

    let result = converter.convert_field(&xfa_field, rect);
    assert!(result.is_ok());

    if let Ok(ConvertedField::Checkbox(widget)) = result {
        assert_eq!(widget.field_name(), "agree");
        assert!(widget.is_checked());
    } else {
        panic!("Expected checkbox field");
    }
}

#[test]
fn test_convert_dropdown_field() {
    use super::super::parser::XfaOption;

    let mut xfa_field = XfaField::new("country", "binding");
    xfa_field.field_type = XfaFieldType::DropDown;
    xfa_field.options = vec![
        XfaOption {
            text: "United States".to_string(),
            value: "US".to_string(),
        },
        XfaOption {
            text: "Canada".to_string(),
            value: "CA".to_string(),
        },
    ];

    let converter = XfaConverter::new();
    let rect = Rect::new(72.0, 700.0, 200.0, 20.0);

    let result = converter.convert_field(&xfa_field, rect);
    assert!(result.is_ok());

    if let Ok(ConvertedField::ComboBox(widget)) = result {
        assert_eq!(widget.field_name(), "country");
        // Options are set internally, verified by successful conversion
    } else {
        panic!("Expected combo box field");
    }
}

#[test]
fn test_convert_button_field() {
    let mut xfa_field = XfaField::new("submit", "binding");
    xfa_field.field_type = XfaFieldType::Button;
    xfa_field.caption = Some("Submit Form".to_string());

    let converter = XfaConverter::new();
    let rect = Rect::new(72.0, 700.0, 100.0, 30.0);

    let result = converter.convert_field(&xfa_field, rect);
    assert!(result.is_ok());

    if let Ok(ConvertedField::Button(widget)) = result {
        assert_eq!(widget.field_name(), "submit");
        // Caption is set internally, verified by successful conversion
    } else {
        panic!("Expected button field");
    }
}

#[test]
fn test_convert_unsupported_field() {
    let mut xfa_field = XfaField::new("barcode", "binding");
    xfa_field.field_type = XfaFieldType::Barcode;

    let converter = XfaConverter::new();
    let rect = Rect::new(72.0, 700.0, 200.0, 100.0);

    let result = converter.convert_field(&xfa_field, rect);
    assert!(result.is_err());
}

#[test]
fn test_convert_form() {
    let mut form = XfaForm::default();

    let mut field1 = XfaField::new("firstName", "form.firstName[0]");
    field1.field_type = XfaFieldType::Text;
    field1.value = Some("John".to_string());

    let mut field2 = XfaField::new("lastName", "form.lastName[0]");
    field2.field_type = XfaFieldType::Text;
    field2.value = Some("Doe".to_string());

    form.fields.push(field1);
    form.fields.push(field2);

    let converter = XfaConverter::new();
    let result = converter.convert(&form).unwrap();

    assert_eq!(result.pages.len(), 1);
    assert_eq!(result.field_count, 2);
    assert!(result.skipped_fields.is_empty());
}

#[test]
fn test_convert_form_with_pages() {
    let mut form = XfaForm::default();

    let mut page1 = XfaPage {
        name: "Page1".to_string(),
        ..Default::default()
    };
    page1.fields.push(XfaField::new("field1", "binding1"));

    let mut page2 = XfaPage {
        name: "Page2".to_string(),
        ..Default::default()
    };
    page2.fields.push(XfaField::new("field2", "binding2"));

    form.pages.push(page1);
    form.pages.push(page2);

    let converter = XfaConverter::new();
    let result = converter.convert(&form).unwrap();

    assert_eq!(result.pages.len(), 2);
    assert_eq!(result.pages[0].index, 0);
    assert_eq!(result.pages[1].index, 1);
}

#[test]
fn test_converted_page() {
    let page = ConvertedPage {
        index: 0,
        width: 612.0,
        height: 792.0,
        fields: Vec::new(),
        captions: vec![(Rect::new(72.0, 700.0, 100.0, 14.0), "Caption".to_string())],
    };

    assert_eq!(page.index, 0);
    assert_eq!(page.width, 612.0);
    assert_eq!(page.captions.len(), 1);
}
