use super::*;

#[test]
fn test_checkbox_new() {
    let checkbox = CheckboxWidget::new("agree", Rect::new(72.0, 700.0, 15.0, 15.0));

    assert_eq!(checkbox.name, "agree");
    assert!(!checkbox.checked);
    assert_eq!(checkbox.export_value, "Yes");
}

#[test]
fn test_checkbox_checked() {
    let checkbox = CheckboxWidget::new("agree", Rect::new(72.0, 700.0, 15.0, 15.0)).checked();

    assert!(checkbox.is_checked());
}

#[test]
fn test_checkbox_export_value() {
    let checkbox = CheckboxWidget::new("opt_in", Rect::new(72.0, 700.0, 15.0, 15.0))
        .with_export_value("Accepted")
        .checked();

    assert_eq!(checkbox.export_value(), "Accepted");
}

#[test]
fn test_checkbox_required() {
    let checkbox = CheckboxWidget::new("terms", Rect::new(72.0, 700.0, 15.0, 15.0)).required();

    assert!(checkbox.flags.contains(ButtonFieldFlags::REQUIRED));
}

#[test]
fn test_checkbox_build_field_dict_checked() {
    let checkbox = CheckboxWidget::new("agree", Rect::new(72.0, 700.0, 15.0, 15.0))
        .with_export_value("Yes")
        .checked();

    let dict = checkbox.build_field_dict();

    assert_eq!(dict.get("FT"), Some(&Object::Name("Btn".to_string())));
    assert_eq!(dict.get("V"), Some(&Object::Name("Yes".to_string())));
}

#[test]
fn test_checkbox_build_field_dict_unchecked() {
    let checkbox = CheckboxWidget::new("agree", Rect::new(72.0, 700.0, 15.0, 15.0));

    let dict = checkbox.build_field_dict();

    assert_eq!(dict.get("V"), Some(&Object::Name("Off".to_string())));
}

#[test]
fn test_checkbox_build_widget_dict() {
    let checkbox = CheckboxWidget::new("agree", Rect::new(72.0, 700.0, 15.0, 15.0))
        .checked()
        .with_tooltip("Check to agree");

    let page_ref = ObjectRef::new(10, 0);
    let dict = checkbox.build_widget_dict(page_ref);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Widget".to_string())));
    assert_eq!(dict.get("AS"), Some(&Object::Name("Yes".to_string())));
    assert!(dict.contains_key("TU")); // Tooltip
    assert!(dict.contains_key("MK")); // Appearance characteristics
}

#[test]
fn test_checkbox_trait_impl() {
    let checkbox = CheckboxWidget::new("test", Rect::new(72.0, 700.0, 15.0, 15.0));

    assert_eq!(checkbox.field_name(), "test");
    assert_eq!(checkbox.field_type(), "Btn");
    assert!(checkbox.needs_appearance());
}

#[test]
fn test_checkbox_colors() {
    let checkbox = CheckboxWidget::new("test", Rect::new(72.0, 700.0, 15.0, 15.0))
        .with_border_color(0.0, 0.0, 1.0)
        .with_background_color(0.9, 0.9, 1.0)
        .with_check_color(0.0, 0.5, 0.0);

    assert_eq!(checkbox.border_color, Some((0.0, 0.0, 1.0)));
    assert_eq!(checkbox.background_color, Some((0.9, 0.9, 1.0)));
    assert_eq!(checkbox.check_color, (0.0, 0.5, 0.0));
}
