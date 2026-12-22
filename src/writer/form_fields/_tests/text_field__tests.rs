use super::*;

#[test]
fn test_text_field_new() {
    let field = TextFieldWidget::new("username", Rect::new(72.0, 700.0, 200.0, 20.0));

    assert_eq!(field.name, "username");
    assert_eq!(field.rect.x, 72.0);
    assert_eq!(field.flags, TextFieldFlags::empty());
}

#[test]
fn test_text_field_with_value() {
    let field =
        TextFieldWidget::new("name", Rect::new(72.0, 700.0, 200.0, 20.0)).with_value("John Doe");

    assert_eq!(field.value, Some("John Doe".to_string()));
}

#[test]
fn test_text_field_multiline() {
    let field = TextFieldWidget::new("comments", Rect::new(72.0, 600.0, 300.0, 100.0)).multiline();

    assert!(field.flags.contains(TextFieldFlags::MULTILINE));
}

#[test]
fn test_text_field_password() {
    let field = TextFieldWidget::new("password", Rect::new(72.0, 700.0, 200.0, 20.0)).password();

    assert!(field.flags.contains(TextFieldFlags::PASSWORD));
}

#[test]
fn test_text_field_required() {
    let field = TextFieldWidget::new("email", Rect::new(72.0, 700.0, 200.0, 20.0)).required();

    assert!(field.flags.contains(TextFieldFlags::REQUIRED));
}

#[test]
fn test_text_field_comb() {
    let field = TextFieldWidget::new("ssn", Rect::new(72.0, 700.0, 200.0, 20.0))
        .with_max_length(9)
        .comb();

    assert!(field.flags.contains(TextFieldFlags::COMB));
    assert_eq!(field.max_length, Some(9));
}

#[test]
fn test_text_field_default_appearance() {
    let field = TextFieldWidget::new("test", Rect::new(72.0, 700.0, 200.0, 20.0))
        .with_font("Cour", 10.0)
        .with_text_color(1.0, 0.0, 0.0);

    let da = field.build_default_appearance();
    assert!(da.contains("/Cour"));
    assert!(da.contains("10"));
    assert!(da.contains("1 0 0 rg"));
}

#[test]
fn test_text_field_build_field_dict() {
    let field = TextFieldWidget::new("test_field", Rect::new(72.0, 700.0, 200.0, 20.0))
        .with_value("Hello")
        .with_max_length(100)
        .required()
        .with_alignment(TextAlignment::Center);

    let dict = field.build_field_dict();

    assert_eq!(dict.get("FT"), Some(&Object::Name("Tx".to_string())));
    assert!(dict.contains_key("T"));
    assert!(dict.contains_key("V"));
    assert!(dict.contains_key("MaxLen"));
    assert!(dict.contains_key("Ff"));
    assert!(dict.contains_key("DA"));
    assert_eq!(dict.get("Q"), Some(&Object::Integer(1))); // Center
}

#[test]
fn test_text_field_build_widget_dict() {
    let field = TextFieldWidget::new("test", Rect::new(72.0, 700.0, 200.0, 20.0))
        .with_tooltip("Enter your name")
        .with_border_color(0.0, 0.0, 1.0)
        .with_background_color(0.9, 0.9, 1.0);

    let page_ref = ObjectRef::new(10, 0);
    let dict = field.build_widget_dict(page_ref);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Widget".to_string())));
    assert!(dict.contains_key("Rect"));
    assert!(dict.contains_key("P"));
    assert!(dict.contains_key("TU")); // Tooltip
    assert!(dict.contains_key("MK")); // Appearance characteristics
}

#[test]
fn test_text_field_no_border() {
    let field = TextFieldWidget::new("test", Rect::new(72.0, 700.0, 200.0, 20.0)).no_border();

    assert!(field.border_color.is_none());
    assert_eq!(field.border_width, 0.0);
}

#[test]
fn test_text_field_trait_impl() {
    let field = TextFieldWidget::new("name", Rect::new(72.0, 700.0, 200.0, 20.0)).required();

    assert_eq!(field.field_name(), "name");
    assert_eq!(field.field_type(), "Tx");
    assert!(field.field_flags() & TextFieldFlags::REQUIRED.bits() != 0);
    assert!(field.needs_appearance());
}

#[test]
fn test_file_select_and_rich_text_set_their_bits() {
    let field = TextFieldWidget::new("f", Rect::new(0.0, 0.0, 10.0, 10.0))
        .file_select()
        .rich_text();
    let dict = field.build_field_dict();
    assert_eq!(dict.get("Ff"), Some(&Object::Integer((1 << 20) | (1 << 25))));
}
