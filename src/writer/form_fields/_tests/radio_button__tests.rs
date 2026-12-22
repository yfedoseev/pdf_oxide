use super::*;

#[test]
fn test_radio_group_new() {
    let group = RadioButtonGroup::new("payment");

    assert_eq!(group.name(), "payment");
    assert!(group.buttons().is_empty());
    assert!(group.selected_value().is_none());
}

#[test]
fn test_radio_group_add_buttons() {
    let group = RadioButtonGroup::new("payment")
        .add_button("credit", Rect::new(72.0, 700.0, 15.0, 15.0), "Credit Card")
        .add_button("paypal", Rect::new(72.0, 680.0, 15.0, 15.0), "PayPal");

    assert_eq!(group.buttons().len(), 2);
    assert_eq!(group.buttons()[0].export_value(), "credit");
    assert_eq!(group.buttons()[1].export_value(), "paypal");
}

#[test]
fn test_radio_group_selected() {
    let group = RadioButtonGroup::new("payment")
        .add_button("credit", Rect::new(72.0, 700.0, 15.0, 15.0), "Credit Card")
        .add_button("paypal", Rect::new(72.0, 680.0, 15.0, 15.0), "PayPal")
        .selected("credit");

    assert_eq!(group.selected_value(), Some("credit"));
}

#[test]
fn test_radio_group_build_parent_dict() {
    let group = RadioButtonGroup::new("payment")
        .add_button("credit", Rect::new(72.0, 700.0, 15.0, 15.0), "Credit Card")
        .selected("credit")
        .no_toggle_to_off();

    let dict = group.build_parent_dict();

    assert_eq!(dict.get("FT"), Some(&Object::Name("Btn".to_string())));
    assert_eq!(dict.get("V"), Some(&Object::Name("credit".to_string())));

    // Check flags include RADIO and NO_TOGGLE_TO_OFF
    if let Some(Object::Integer(flags)) = dict.get("Ff") {
        assert!(*flags & (ButtonFieldFlags::RADIO.bits() as i64) != 0);
        assert!(*flags & (ButtonFieldFlags::NO_TOGGLE_TO_OFF.bits() as i64) != 0);
    } else {
        panic!("Expected Ff to be an integer");
    }
}

#[test]
fn test_radio_group_build_entries() {
    let group = RadioButtonGroup::new("payment")
        .add_button("credit", Rect::new(72.0, 700.0, 15.0, 15.0), "Credit Card")
        .add_button("paypal", Rect::new(72.0, 680.0, 15.0, 15.0), "PayPal")
        .selected("credit");

    let page_ref = ObjectRef::new(10, 0);
    let (parent, entries) = group.build_entries(page_ref);

    assert!(!parent.is_empty());
    assert_eq!(entries.len(), 2);

    // First button should be selected
    assert_eq!(entries[0].widget_dict.get("AS"), Some(&Object::Name("credit".to_string())));

    // Second button should be off
    assert_eq!(entries[1].widget_dict.get("AS"), Some(&Object::Name("Off".to_string())));
}

#[test]
fn test_radio_button_widget() {
    let button = RadioButtonWidget::new("option1", Rect::new(72.0, 700.0, 15.0, 15.0), "Option 1")
        .with_border_color(0.0, 0.0, 1.0)
        .with_background_color(0.9, 0.9, 1.0);

    assert_eq!(button.export_value(), "option1");
    assert_eq!(button.label(), "Option 1");
    assert_eq!(button.border_color, Some((0.0, 0.0, 1.0)));
}

#[test]
fn test_radio_button_widget_dict() {
    let button = RadioButtonWidget::new("yes", Rect::new(72.0, 700.0, 15.0, 15.0), "Yes");
    let page_ref = ObjectRef::new(10, 0);

    let dict = button.build_widget_dict(page_ref, true);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Widget".to_string())));
    assert_eq!(dict.get("AS"), Some(&Object::Name("yes".to_string())));
}

#[test]
fn test_radio_required() {
    let group = RadioButtonGroup::new("required_choice")
        .add_button("a", Rect::new(72.0, 700.0, 15.0, 15.0), "A")
        .required();

    assert!(group.flags.contains(ButtonFieldFlags::REQUIRED));
}

#[test]
fn test_radios_in_unison_sets_its_bit() {
    let group = RadioButtonGroup::new("g").radios_in_unison();
    assert!(group.flags.contains(ButtonFieldFlags::RADIOS_IN_UNISON));
    let (parent, _) = group.build_entries(ObjectRef::new(0, 0));
    match parent.get("Ff") {
        Some(Object::Integer(f)) => assert!(*f & (1 << 25) != 0),
        other => panic!("Ff: {other:?}"),
    }
}
