use super::*;

#[test]
fn test_push_button_new() {
    let button = PushButtonWidget::new("submit", Rect::new(72.0, 100.0, 80.0, 25.0));

    assert_eq!(button.name, "submit");
    assert!(button.flags.contains(ButtonFieldFlags::PUSHBUTTON));
}

#[test]
fn test_push_button_submit() {
    let button = PushButtonWidget::submit(
        "submit",
        Rect::new(72.0, 100.0, 80.0, 25.0),
        "https://example.com/submit",
    );

    assert_eq!(button.caption, "Submit");
    assert!(button.action.is_some());
}

#[test]
fn test_push_button_reset() {
    let button = PushButtonWidget::reset("reset", Rect::new(160.0, 100.0, 80.0, 25.0));

    assert_eq!(button.caption, "Reset");
    if let Some(FormAction::ResetForm) = button.action {
        // OK
    } else {
        panic!("Expected ResetForm action");
    }
}

#[test]
fn test_push_button_with_javascript() {
    let button = PushButtonWidget::new("calc", Rect::new(72.0, 100.0, 80.0, 25.0))
        .with_caption("Calculate")
        .with_action(FormAction::JavaScript {
            script: "app.alert('Hello');".to_string(),
        });

    let action_dict = button.build_action_dict().unwrap();
    assert_eq!(action_dict.get("S"), Some(&Object::Name("JavaScript".to_string())));
}

#[test]
fn test_push_button_build_field_dict() {
    let button = PushButtonWidget::new("btn", Rect::new(72.0, 100.0, 80.0, 25.0));

    let dict = button.build_field_dict();

    assert_eq!(dict.get("FT"), Some(&Object::Name("Btn".to_string())));

    // Check PUSHBUTTON flag is set
    if let Some(Object::Integer(flags)) = dict.get("Ff") {
        assert!(*flags & (ButtonFieldFlags::PUSHBUTTON.bits() as i64) != 0);
    }
}

#[test]
fn test_push_button_build_widget_dict() {
    let button = PushButtonWidget::new("submit", Rect::new(72.0, 100.0, 80.0, 25.0))
        .with_caption("Submit")
        .with_action(FormAction::SubmitForm {
            url: "https://example.com".to_string(),
            flags: SubmitFormFlags::html(),
        })
        .with_tooltip("Click to submit");

    let page_ref = ObjectRef::new(10, 0);
    let dict = button.build_widget_dict(page_ref);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Widget".to_string())));
    assert!(dict.contains_key("A")); // Action
    assert!(dict.contains_key("TU")); // Tooltip
    assert!(dict.contains_key("MK")); // Appearance characteristics with caption
}

#[test]
fn test_push_button_trait_impl() {
    let button = PushButtonWidget::new("test", Rect::new(72.0, 100.0, 80.0, 25.0));

    assert_eq!(button.field_name(), "test");
    assert_eq!(button.field_type(), "Btn");
    assert!(button.field_flags() & ButtonFieldFlags::PUSHBUTTON.bits() != 0);
}

/// Table 237 (ISO 32000-1 §12.7.5.2): every flag at the value of its bit
/// position, bits counted from 1.
#[test]
fn test_each_submit_flag_is_written_at_the_bit_the_table_gives_it() {
    let single: [(fn(&mut SubmitFormFlags), u32); 12] = [
        (|f| f.include_no_value_fields = true, 2),
        (|f| f.export_format_html = true, 3),
        (|f| f.get_method = true, 4),
        (|f| f.submit_coordinates = true, 5),
        (|f| f.xfdf = true, 6),
        (|f| f.include_append_saves = true, 7),
        (|f| f.include_annotations = true, 8),
        (|f| f.submit_pdf = true, 9),
        (|f| f.canonical_format = true, 10),
        (|f| f.excl_non_user_annots = true, 11),
        (|f| f.excl_f_key = true, 12),
        (|f| f.embed_form = true, 14),
    ];
    for (set, bit) in single {
        let mut flags = SubmitFormFlags::default();
        set(&mut flags);
        assert_eq!(flags.to_bits(), 1i64 << (bit - 1), "table bit {bit}");
    }
}

/// `html()` sets ExportFormat, `fdf()` leaves it clear (the FDF state),
/// `xfdf()` sets bit 6 and `pdf()` bit 9.
#[test]
fn test_submit_format_constructors_set_the_format_bits() {
    assert_eq!(SubmitFormFlags::html().to_bits(), 1 << 2);
    assert_eq!(SubmitFormFlags::fdf().to_bits() & (1 << 2), 0);
    assert_eq!(SubmitFormFlags::fdf().to_bits(), 0);
    assert_eq!(SubmitFormFlags::xfdf().to_bits(), 1 << 5);
    assert_eq!(SubmitFormFlags::pdf().to_bits(), 1 << 8);
}

#[test]
fn test_goto_named_action_is_a_same_document_goto() {
    let button = PushButtonWidget::new("go", Rect::new(72.0, 100.0, 80.0, 25.0)).with_action(
        FormAction::GoToNamed {
            name: "chapter1".to_string(),
        },
    );
    let dict = button.build_action_dict().unwrap();
    assert_eq!(dict.get("S"), Some(&Object::Name("GoTo".to_string())));
    assert_eq!(dict.get("D"), Some(&Object::text_string("chapter1")));
    assert!(!dict.contains_key("F"));
}
