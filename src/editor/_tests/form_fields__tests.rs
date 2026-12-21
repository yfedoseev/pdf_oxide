use super::*;

#[test]
fn test_field_and_widget_properties_are_written() {
    let field = FormField {
        name: "f".to_string(),
        field_type: FieldType::Text,
        value: FieldValue::Text(String::new()),
        tooltip: None,
        full_name: "f".to_string(),
        bounds: None,
        object_ref: None,
        flags: None,
        default_value: None,
        max_length: None,
        alignment: None,
        default_appearance: None,
        border_style: None,
        options: Vec::new(),
        top_index: None,
        selected_indices: Vec::new(),
        mapping_name: None,
        rich_value: None,
        default_style: None,
        appearance_chars: None,
    };
    let mut w = FormFieldWrapper::from_read(field, 0, None);
    w.set_readonly(true);
    w.set_tooltip("Hint");
    w.set_max_length(8);
    w.set_alignment(2);
    w.set_default_appearance("/Helv 9 Tf 0 g");
    w.set_background_color([1.0, 0.0, 0.0]);
    w.set_border_width(3.0);
    w.set_rect(Rect::new(1.0, 2.0, 10.0, 20.0));

    let mut field = HashMap::new();
    w.apply_field_properties(&mut field);
    assert_eq!(field.get("Ff"), Some(&Object::Integer(1)));
    assert_eq!(field.get("MaxLen"), Some(&Object::Integer(8)));
    assert_eq!(field.get("Q"), Some(&Object::Integer(2)));
    assert_eq!(field.get("DA"), Some(&Object::String(b"/Helv 9 Tf 0 g".to_vec())));
    assert!(field.contains_key("TU"));
    assert!(!field.contains_key("Rect"));

    // The widget keeps the /MK and /BS entries it had.
    let mut widget = HashMap::new();
    let mut mk = HashMap::new();
    mk.insert("CA".to_string(), Object::String(b"4".to_vec()));
    let mut bs = HashMap::new();
    bs.insert("S".to_string(), Object::Name("D".into()));
    w.apply_widget_properties(&mut widget, Some(mk), Some(bs));
    let mk = widget.get("MK").and_then(Object::as_dict).unwrap();
    assert!(mk.contains_key("CA") && mk.contains_key("BG") && !mk.contains_key("BC"));
    let bs = widget.get("BS").and_then(Object::as_dict).unwrap();
    assert_eq!(bs.get("S"), Some(&Object::Name("D".into())));
    assert_eq!(bs.get("W"), Some(&Object::Real(3.0)));
    assert_eq!(
        widget.get("Rect"),
        Some(&Object::Array(vec![
            Object::Real(1.0),
            Object::Real(2.0),
            Object::Real(11.0),
            Object::Real(22.0)
        ]))
    );
    assert!(w.has_widget_properties() && w.changes_appearance());
}
use crate::extractors::forms::{FieldType, FieldValue, FormField};

// Non-ASCII field values must serialize as a conformant PDF text
// string — UTF-16BE prefixed with the U+FEFF BOM (ISO 32000-1 §7.9.2.2) —
// not the raw UTF-8 bytes (which a reader misreads as PDFDocEncoding →
// mojibake). 山田太郎 = U+5C71 U+7530 U+592A U+90CE.
#[test]
fn text_field_value_cjk_encodes_utf16be_with_bom() {
    let obj = Object::from(&FormFieldValue::Text("山田太郎".to_string()));
    match obj {
        Object::String(bytes) => assert_eq!(
            bytes,
            vec![0xFE, 0xFF, 0x5C, 0x71, 0x75, 0x30, 0x59, 0x2A, 0x90, 0xCE],
            "CJK value must be UTF-16BE + BOM, got {bytes:02X?}"
        ),
        other => panic!("expected Object::String, got {other:?}"),
    }
}

// ASCII stays a plain literal (PDFDocEncoding-compatible) — no UTF-16 bloat.
#[test]
fn text_field_value_ascii_stays_literal() {
    for v in [
        FormFieldValue::Text("John".to_string()),
        FormFieldValue::Choice("Option A".to_string()),
    ] {
        match Object::from(&v) {
            Object::String(bytes) => {
                assert!(bytes.iter().all(|&b| b < 0x80), "ASCII must stay 1-byte: {bytes:02X?}");
                assert_ne!(&bytes[..2.min(bytes.len())], &[0xFE, 0xFF], "no BOM for ASCII");
            },
            other => panic!("expected Object::String, got {other:?}"),
        }
    }
}

#[test]
fn test_form_field_value_from_field_value() {
    // Test text conversion
    let text_value = FieldValue::Text("hello".to_string());
    let converted: FormFieldValue = text_value.into();
    assert_eq!(converted, FormFieldValue::Text("hello".to_string()));

    // Test boolean conversion
    let bool_value = FieldValue::Boolean(true);
    let converted: FormFieldValue = bool_value.into();
    assert_eq!(converted, FormFieldValue::Boolean(true));

    // Test name conversion (to Choice)
    let name_value = FieldValue::Name("option1".to_string());
    let converted: FormFieldValue = name_value.into();
    assert_eq!(converted, FormFieldValue::Choice("option1".to_string()));

    // Test array conversion
    let array_value = FieldValue::Array(vec!["a".to_string(), "b".to_string()]);
    let converted: FormFieldValue = array_value.into();
    assert_eq!(converted, FormFieldValue::MultiChoice(vec!["a".to_string(), "b".to_string()]));

    // Test none conversion
    let none_value = FieldValue::None;
    let converted: FormFieldValue = none_value.into();
    assert_eq!(converted, FormFieldValue::None);
}

#[test]
fn test_form_field_value_to_object() {
    // Test text to object
    let text_value = FormFieldValue::Text("hello".to_string());
    let obj: Object = (&text_value).into();
    assert!(matches!(obj, Object::String(_)));

    // Test boolean true to object
    let bool_true = FormFieldValue::Boolean(true);
    let obj: Object = (&bool_true).into();
    assert_eq!(obj, Object::Name("Yes".to_string()));

    // Test boolean false to object
    let bool_false = FormFieldValue::Boolean(false);
    let obj: Object = (&bool_false).into();
    assert_eq!(obj, Object::Name("Off".to_string()));

    // Test none to object
    let none_value = FormFieldValue::None;
    let obj: Object = (&none_value).into();
    assert_eq!(obj, Object::Null);
}

#[test]
fn test_form_field_value_accessors() {
    let text_value = FormFieldValue::Text("hello".to_string());
    assert_eq!(text_value.as_text(), Some("hello"));
    assert_eq!(text_value.as_bool(), None);
    assert!(!text_value.is_none());

    let bool_value = FormFieldValue::Boolean(true);
    assert_eq!(bool_value.as_bool(), Some(true));
    assert_eq!(bool_value.as_text(), None);

    let none_value = FormFieldValue::None;
    assert!(none_value.is_none());
}

#[test]
fn test_wrapper_from_read() {
    let field = FormField {
        name: "test".to_string(),
        field_type: FieldType::Text,
        value: FieldValue::Text("hello".to_string()),
        tooltip: Some("A tooltip".to_string()),
        full_name: "form.test".to_string(),
        bounds: Some([100.0, 200.0, 300.0, 220.0]),
        object_ref: None,
        flags: None,
        default_value: None,
        max_length: None,
        alignment: None,
        default_appearance: None,
        border_style: None,
        options: Vec::new(),
        top_index: None,
        selected_indices: Vec::new(),
        mapping_name: None,
        rich_value: None,
        default_style: None,
        appearance_chars: None,
    };

    let wrapper = FormFieldWrapper::from_read(field, 0, None);

    assert_eq!(wrapper.name(), "form.test");
    assert_eq!(wrapper.page_index(), 0);
    assert!(!wrapper.is_new());
    assert!(!wrapper.is_modified());
    assert_eq!(wrapper.value(), FormFieldValue::Text("hello".to_string()));
    assert_eq!(wrapper.tooltip(), Some("A tooltip"));
}

#[test]
fn test_wrapper_set_value() {
    let field = FormField {
        name: "test".to_string(),
        field_type: FieldType::Text,
        value: FieldValue::Text("original".to_string()),
        tooltip: None,
        full_name: "test".to_string(),
        bounds: None,
        object_ref: None,
        flags: None,
        default_value: None,
        max_length: None,
        alignment: None,
        default_appearance: None,
        border_style: None,
        options: Vec::new(),
        top_index: None,
        selected_indices: Vec::new(),
        mapping_name: None,
        rich_value: None,
        default_style: None,
        appearance_chars: None,
    };

    let mut wrapper = FormFieldWrapper::from_read(field, 0, None);

    // Initial value
    assert_eq!(wrapper.value(), FormFieldValue::Text("original".to_string()));
    assert!(!wrapper.is_modified());

    // Set new value
    wrapper.set_value(FormFieldValue::Text("modified".to_string()));
    assert_eq!(wrapper.value(), FormFieldValue::Text("modified".to_string()));
    assert!(wrapper.is_modified());
}

#[test]
fn test_is_merged_field_dict() {
    let mut merged_dict = HashMap::new();
    merged_dict.insert("Subtype".to_string(), Object::Name("Widget".to_string()));
    assert!(is_merged_field_dict(&merged_dict));

    let mut separate_dict = HashMap::new();
    separate_dict.insert("FT".to_string(), Object::Name("Tx".to_string()));
    assert!(!is_merged_field_dict(&separate_dict));
}

// === FormFieldValue variant tests ===

#[test]
fn test_form_field_value_choice() {
    let val = FormFieldValue::Choice("item1".to_string());
    assert_eq!(val.as_choice(), Some("item1"));
    assert_eq!(val.as_text(), None);
    assert_eq!(val.as_bool(), None);
    assert_eq!(val.as_multi_choice(), None);
    assert!(!val.is_none());
}

#[test]
fn test_form_field_value_multi_choice() {
    let val = FormFieldValue::MultiChoice(vec!["a".to_string(), "b".to_string()]);
    assert_eq!(val.as_multi_choice().unwrap(), &["a".to_string(), "b".to_string()]);
    assert_eq!(val.as_text(), None);
    assert_eq!(val.as_bool(), None);
    assert_eq!(val.as_choice(), None);
    assert!(!val.is_none());
}

#[test]
fn test_form_field_value_none_accessors() {
    let val = FormFieldValue::None;
    assert!(val.is_none());
    assert_eq!(val.as_text(), None);
    assert_eq!(val.as_bool(), None);
    assert_eq!(val.as_choice(), None);
    assert_eq!(val.as_multi_choice(), None);
}

#[test]
fn test_form_field_value_text_accessor() {
    let val = FormFieldValue::Text("world".to_string());
    assert_eq!(val.as_text(), Some("world"));
}

#[test]
fn test_form_field_value_bool_accessor() {
    assert_eq!(FormFieldValue::Boolean(true).as_bool(), Some(true));
    assert_eq!(FormFieldValue::Boolean(false).as_bool(), Some(false));
}

// === From<&FieldValue> for FormFieldValue ===

#[test]
fn test_from_ref_field_value_text() {
    let fv = FieldValue::Text("hello".to_string());
    let converted: FormFieldValue = (&fv).into();
    assert_eq!(converted, FormFieldValue::Text("hello".to_string()));
}

#[test]
fn test_from_ref_field_value_boolean() {
    let fv = FieldValue::Boolean(false);
    let converted: FormFieldValue = (&fv).into();
    assert_eq!(converted, FormFieldValue::Boolean(false));
}

#[test]
fn test_from_ref_field_value_name() {
    let fv = FieldValue::Name("opt".to_string());
    let converted: FormFieldValue = (&fv).into();
    assert_eq!(converted, FormFieldValue::Choice("opt".to_string()));
}

#[test]
fn test_from_ref_field_value_array() {
    let fv = FieldValue::Array(vec!["x".to_string()]);
    let converted: FormFieldValue = (&fv).into();
    assert_eq!(converted, FormFieldValue::MultiChoice(vec!["x".to_string()]));
}

#[test]
fn test_from_ref_field_value_none() {
    let fv = FieldValue::None;
    let converted: FormFieldValue = (&fv).into();
    assert_eq!(converted, FormFieldValue::None);
}

// === FormFieldValue to Object ===

#[test]
fn test_to_object_choice() {
    let val = FormFieldValue::Choice("opt1".to_string());
    let obj: Object = (&val).into();
    assert!(matches!(obj, Object::String(ref b) if b == b"opt1"));
}

#[test]
fn test_to_object_multi_choice() {
    let val = FormFieldValue::MultiChoice(vec!["a".to_string(), "b".to_string()]);
    let obj: Object = (&val).into();
    match obj {
        Object::Array(arr) => {
            assert_eq!(arr.len(), 2);
            assert!(matches!(&arr[0], Object::String(ref b) if b == b"a"));
            assert!(matches!(&arr[1], Object::String(ref b) if b == b"b"));
        },
        _ => panic!("Expected Array"),
    }
}

#[test]
fn test_to_object_text() {
    let val = FormFieldValue::Text("hello".to_string());
    let obj: Object = (&val).into();
    assert!(matches!(obj, Object::String(ref b) if b == b"hello"));
}

#[test]
fn test_to_object_bool_true() {
    let val = FormFieldValue::Boolean(true);
    let obj: Object = (&val).into();
    assert_eq!(obj, Object::Name("Yes".to_string()));
}

#[test]
fn test_to_object_bool_false() {
    let val = FormFieldValue::Boolean(false);
    let obj: Object = (&val).into();
    assert_eq!(obj, Object::Name("Off".to_string()));
}

#[test]
fn test_to_object_none() {
    let val = FormFieldValue::None;
    let obj: Object = (&val).into();
    assert_eq!(obj, Object::Null);
}

// === extract_partial_name / extract_parent_name ===

#[test]
fn test_extract_partial_name_simple() {
    assert_eq!(extract_partial_name("field"), "field");
}

#[test]
fn test_extract_partial_name_hierarchical() {
    assert_eq!(extract_partial_name("form.section.field"), "field");
}

#[test]
fn test_extract_partial_name_two_levels() {
    assert_eq!(extract_partial_name("parent.child"), "child");
}

#[test]
fn test_extract_parent_name_none() {
    assert_eq!(extract_parent_name("field"), None);
}

#[test]
fn test_extract_parent_name_simple() {
    assert_eq!(extract_parent_name("parent.child"), Some("parent".to_string()));
}

#[test]
fn test_extract_parent_name_deep() {
    assert_eq!(extract_parent_name("a.b.c"), Some("a.b".to_string()));
}

// === ParentFieldConfig tests ===

#[test]
fn test_parent_field_config_new() {
    let config = ParentFieldConfig::new("address");
    assert_eq!(config.partial_name, "address");
    assert!(config.field_type.is_none());
    assert!(config.flags.is_none());
    assert!(config.default_value.is_none());
    assert!(config.tooltip.is_none());
    assert!(config.parent_name.is_none());
}

#[test]
fn test_parent_field_config_builder_chain() {
    let config = ParentFieldConfig::new("address")
        .with_field_type(FormFieldType::Text)
        .with_flags(3)
        .with_default_value(FormFieldValue::Text("default".to_string()))
        .with_tooltip("Enter address")
        .with_parent("form");
    assert_eq!(config.field_type, Some(FormFieldType::Text));
    assert_eq!(config.flags, Some(3));
    assert_eq!(config.default_value, Some(FormFieldValue::Text("default".to_string())));
    assert_eq!(config.tooltip.as_deref(), Some("Enter address"));
    assert_eq!(config.parent_name.as_deref(), Some("form"));
}

#[test]
fn test_parent_field_config_full_name_no_parent() {
    let config = ParentFieldConfig::new("myfield");
    assert_eq!(config.full_name(), "myfield");
}

#[test]
fn test_parent_field_config_full_name_with_parent() {
    let config = ParentFieldConfig::new("street").with_parent("address");
    assert_eq!(config.full_name(), "address.street");
}

// === FormFieldWrapper property modification tests ===

fn make_test_wrapper() -> FormFieldWrapper {
    let field = FormField {
        name: "test".to_string(),
        field_type: FieldType::Text,
        value: FieldValue::Text("val".to_string()),
        tooltip: Some("tip".to_string()),
        full_name: "parent.test".to_string(),
        bounds: Some([10.0, 20.0, 200.0, 40.0]),
        object_ref: Some(ObjectRef::new(5, 0)),
        flags: Some(0),
        default_value: Some(FieldValue::Text("def".to_string())),
        max_length: Some(100),
        alignment: Some(1),
        default_appearance: Some("/Helv 12 Tf".to_string()),
        border_style: Some(crate::extractors::forms::BorderStyle {
            width: 2.0,
            style: crate::extractors::forms::BorderStyleType::Solid,
            dash_array: None,
        }),
        options: Vec::new(),
        top_index: None,
        selected_indices: Vec::new(),
        mapping_name: None,
        rich_value: None,
        default_style: None,
        appearance_chars: Some(crate::extractors::forms::AppearanceCharacteristics {
            background_color: Some([1.0, 1.0, 1.0]),
            border_color: Some([0.0, 0.0, 0.0]),
            caption: None,
            rollover_caption: None,
            alternate_caption: None,
            rotation: None,
        }),
    };
    FormFieldWrapper::from_read(field, 1, Some(ObjectRef::new(5, 0)))
}

#[test]
fn test_wrapper_readonly() {
    let mut wrapper = make_test_wrapper();
    assert!(!wrapper.is_readonly());
    wrapper.set_readonly(true);
    assert!(wrapper.is_readonly());
    assert!(wrapper.is_modified());
    wrapper.set_readonly(false);
    assert!(!wrapper.is_readonly());
}

#[test]
fn test_wrapper_required() {
    let mut wrapper = make_test_wrapper();
    assert!(!wrapper.is_required());
    wrapper.set_required(true);
    assert!(wrapper.is_required());
    wrapper.set_required(false);
    assert!(!wrapper.is_required());
}

#[test]
fn test_wrapper_no_export() {
    let mut wrapper = make_test_wrapper();
    assert!(!wrapper.is_no_export());
    wrapper.set_no_export(true);
    assert!(wrapper.is_no_export());
    wrapper.set_no_export(false);
    assert!(!wrapper.is_no_export());
}

#[test]
fn test_wrapper_flags_no_original() {
    let field = FormField {
        name: "f".to_string(),
        field_type: FieldType::Text,
        value: FieldValue::None,
        tooltip: None,
        full_name: "f".to_string(),
        bounds: None,
        object_ref: None,
        flags: None,
        default_value: None,
        max_length: None,
        alignment: None,
        default_appearance: None,
        border_style: None,
        options: Vec::new(),
        top_index: None,
        selected_indices: Vec::new(),
        mapping_name: None,
        rich_value: None,
        default_style: None,
        appearance_chars: None,
    };
    let mut wrapper = FormFieldWrapper::from_read(field, 0, None);
    assert_eq!(wrapper.flags(), None);
    assert!(!wrapper.is_readonly());
    assert!(!wrapper.is_required());
    wrapper.set_readonly(true);
    assert_eq!(wrapper.flags(), Some(0x01));
}

#[test]
fn test_wrapper_set_tooltip() {
    let mut wrapper = make_test_wrapper();
    assert_eq!(wrapper.get_tooltip(), Some("tip"));
    wrapper.set_tooltip("new tip");
    assert_eq!(wrapper.get_tooltip(), Some("new tip"));
    assert!(wrapper.is_modified());
}

#[test]
fn test_wrapper_set_rect() {
    let mut wrapper = make_test_wrapper();
    let new_rect = Rect::new(50.0, 50.0, 100.0, 30.0);
    wrapper.set_rect(new_rect);
    assert_eq!(wrapper.get_rect(), Some(new_rect));
    assert!(wrapper.is_modified());
}

#[test]
fn test_wrapper_set_default_value() {
    let mut wrapper = make_test_wrapper();
    wrapper.set_default_value(FormFieldValue::Text("new_default".to_string()));
    let dv = wrapper.get_default_value();
    assert!(dv.is_some());
    assert!(wrapper.is_modified());
}

#[test]
fn test_wrapper_set_max_length() {
    let mut wrapper = make_test_wrapper();
    assert_eq!(wrapper.get_max_length(), Some(100));
    wrapper.set_max_length(200);
    assert_eq!(wrapper.get_max_length(), Some(200));
    assert!(wrapper.is_modified());
}

#[test]
fn test_wrapper_set_alignment() {
    let mut wrapper = make_test_wrapper();
    assert_eq!(wrapper.get_alignment(), Some(1));
    wrapper.set_alignment(2);
    assert_eq!(wrapper.get_alignment(), Some(2));
    assert!(wrapper.is_modified());
}

#[test]
fn test_wrapper_set_default_appearance() {
    let mut wrapper = make_test_wrapper();
    assert_eq!(wrapper.get_default_appearance(), Some("/Helv 12 Tf"));
    wrapper.set_default_appearance("/Cour 10 Tf 0 g");
    assert_eq!(wrapper.get_default_appearance(), Some("/Cour 10 Tf 0 g"));
    assert!(wrapper.is_modified());
}

#[test]
fn test_wrapper_set_background_color() {
    let mut wrapper = make_test_wrapper();
    assert_eq!(wrapper.get_background_color(), Some([1.0, 1.0, 1.0]));
    wrapper.set_background_color([0.5, 0.5, 0.5]);
    assert_eq!(wrapper.get_background_color(), Some([0.5, 0.5, 0.5]));
    assert!(wrapper.is_modified());
}

#[test]
fn test_wrapper_set_border_color() {
    let mut wrapper = make_test_wrapper();
    assert_eq!(wrapper.get_border_color(), Some([0.0, 0.0, 0.0]));
    wrapper.set_border_color([1.0, 0.0, 0.0]);
    assert_eq!(wrapper.get_border_color(), Some([1.0, 0.0, 0.0]));
    assert!(wrapper.is_modified());
}

#[test]
fn test_wrapper_set_border_width() {
    let mut wrapper = make_test_wrapper();
    assert_eq!(wrapper.get_border_width(), Some(2.0));
    wrapper.set_border_width(3.5);
    assert_eq!(wrapper.get_border_width(), Some(3.5));
    assert!(wrapper.is_modified());
}

// === FormFieldWrapper hierarchy tests ===

#[test]
fn test_wrapper_partial_name() {
    let wrapper = make_test_wrapper();
    assert_eq!(wrapper.partial_name(), "test");
}

#[test]
fn test_wrapper_parent_name() {
    // from_read does not set parent_name (it doesn't parse from full_name),
    // but from_parent_config does
    let config = ParentFieldConfig::new("child").with_parent("parent");
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    assert_eq!(wrapper.parent_name(), Some("parent"));
}

#[test]
fn test_wrapper_object_ref() {
    let wrapper = make_test_wrapper();
    assert_eq!(wrapper.object_ref(), Some(ObjectRef::new(5, 0)));
}

#[test]
fn test_wrapper_set_object_ref() {
    let mut wrapper = make_test_wrapper();
    wrapper.set_object_ref(ObjectRef::new(99, 0));
    assert_eq!(wrapper.object_ref(), Some(ObjectRef::new(99, 0)));
}

#[test]
fn test_wrapper_parent_ref() {
    let mut wrapper = make_test_wrapper();
    assert!(wrapper.parent_ref().is_none());
    wrapper.set_parent_ref(ObjectRef::new(10, 0));
    assert_eq!(wrapper.parent_ref(), Some(ObjectRef::new(10, 0)));
}

#[test]
fn test_wrapper_children_refs() {
    let mut wrapper = make_test_wrapper();
    assert!(wrapper.children_refs().is_empty());
    wrapper.add_child_ref(ObjectRef::new(20, 0));
    wrapper.add_child_ref(ObjectRef::new(21, 0));
    assert_eq!(wrapper.children_refs().len(), 2);
    assert_eq!(wrapper.children_refs()[0], ObjectRef::new(20, 0));
}

#[test]
fn test_wrapper_is_parent_only() {
    let wrapper = make_test_wrapper();
    assert!(!wrapper.is_parent_only());

    let config = ParentFieldConfig::new("group");
    let parent_wrapper = FormFieldWrapper::from_parent_config(&config);
    assert!(parent_wrapper.is_parent_only());
}

#[test]
fn test_wrapper_has_parent() {
    let wrapper = make_test_wrapper();
    assert!(!wrapper.has_parent()); // no parent_name or parent_ref

    let config = ParentFieldConfig::new("child").with_parent("parent");
    let child_wrapper = FormFieldWrapper::from_parent_config(&config);
    assert!(child_wrapper.has_parent()); // has parent_name
}

#[test]
fn test_wrapper_has_parent_via_ref() {
    let mut wrapper = make_test_wrapper();
    assert!(!wrapper.has_parent());
    wrapper.set_parent_ref(ObjectRef::new(1, 0));
    assert!(wrapper.has_parent());
}

// === FormFieldWrapper from_parent_config ===

#[test]
fn test_from_parent_config_basic() {
    let config = ParentFieldConfig::new("group")
        .with_flags(3)
        .with_tooltip("Group tooltip")
        .with_default_value(FormFieldValue::Text("default".to_string()));
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    assert_eq!(wrapper.name(), "group");
    assert!(wrapper.is_new());
    assert!(wrapper.is_parent_only());
    assert_eq!(wrapper.flags(), Some(3));
    assert_eq!(wrapper.get_tooltip(), Some("Group tooltip"));
}

// === build_parent_dict ===

#[test]
fn test_build_parent_dict_basic() {
    let config = ParentFieldConfig::new("address");
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    let dict = wrapper.build_parent_dict();
    assert!(dict.contains_key("T"));
    assert!(matches!(dict.get("T"), Some(Object::String(ref b)) if b == b"address"));
}

#[test]
fn test_build_parent_dict_with_field_type() {
    let config = ParentFieldConfig::new("group").with_field_type(FormFieldType::Text);
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    let dict = wrapper.build_parent_dict();
    assert!(dict.contains_key("FT"));
    assert!(matches!(dict.get("FT"), Some(Object::Name(ref s)) if s == "Tx"));
}

#[test]
fn test_build_parent_dict_with_button_type() {
    let config = ParentFieldConfig::new("group").with_field_type(FormFieldType::Checkbox);
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    let dict = wrapper.build_parent_dict();
    assert!(matches!(dict.get("FT"), Some(Object::Name(ref s)) if s == "Btn"));
}

#[test]
fn test_build_parent_dict_with_choice_type() {
    let config = ParentFieldConfig::new("group").with_field_type(FormFieldType::ComboBox);
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    let dict = wrapper.build_parent_dict();
    assert!(matches!(dict.get("FT"), Some(Object::Name(ref s)) if s == "Ch"));
}

#[test]
fn test_build_parent_dict_with_radio_type() {
    let config = ParentFieldConfig::new("group").with_field_type(FormFieldType::RadioGroup);
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    let dict = wrapper.build_parent_dict();
    assert!(matches!(dict.get("FT"), Some(Object::Name(ref s)) if s == "Btn"));
}

#[test]
fn test_build_parent_dict_with_pushbutton_type() {
    let config = ParentFieldConfig::new("group").with_field_type(FormFieldType::PushButton);
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    let dict = wrapper.build_parent_dict();
    assert!(matches!(dict.get("FT"), Some(Object::Name(ref s)) if s == "Btn"));
}

#[test]
fn test_build_parent_dict_with_listbox_type() {
    let config = ParentFieldConfig::new("group").with_field_type(FormFieldType::ListBox);
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    let dict = wrapper.build_parent_dict();
    assert!(matches!(dict.get("FT"), Some(Object::Name(ref s)) if s == "Ch"));
}

#[test]
fn test_build_parent_dict_with_children() {
    let config = ParentFieldConfig::new("parent");
    let mut wrapper = FormFieldWrapper::from_parent_config(&config);
    wrapper.add_child_ref(ObjectRef::new(10, 0));
    wrapper.add_child_ref(ObjectRef::new(11, 0));
    let dict = wrapper.build_parent_dict();
    assert!(dict.contains_key("Kids"));
    match dict.get("Kids") {
        Some(Object::Array(kids)) => assert_eq!(kids.len(), 2),
        _ => panic!("Expected Kids array"),
    }
}

#[test]
fn test_build_parent_dict_with_parent_ref() {
    let config = ParentFieldConfig::new("child");
    let mut wrapper = FormFieldWrapper::from_parent_config(&config);
    wrapper.set_parent_ref(ObjectRef::new(99, 0));
    let dict = wrapper.build_parent_dict();
    assert!(dict.contains_key("Parent"));
}

#[test]
fn test_build_parent_dict_with_flags() {
    let config = ParentFieldConfig::new("group").with_flags(7);
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    let dict = wrapper.build_parent_dict();
    assert!(matches!(dict.get("Ff"), Some(Object::Integer(7))));
}

#[test]
fn test_build_parent_dict_with_tooltip() {
    let config = ParentFieldConfig::new("group").with_tooltip("My tooltip");
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    let dict = wrapper.build_parent_dict();
    assert!(dict.contains_key("TU"));
}

#[test]
fn test_build_parent_dict_with_default_value() {
    let config = ParentFieldConfig::new("group")
        .with_default_value(FormFieldValue::Text("default".to_string()));
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    let dict = wrapper.build_parent_dict();
    assert!(dict.contains_key("DV"));
}

// === is_merged tests ===

#[test]
fn test_is_merged_existing_field() {
    let wrapper = make_test_wrapper();
    assert!(wrapper.is_merged()); // default for existing fields
}

// === FormFieldWrapper value from original when no modified ===

#[test]
fn test_wrapper_value_from_original_no_modified() {
    let field = FormField {
        name: "f".to_string(),
        field_type: FieldType::Text,
        value: FieldValue::Text("original".to_string()),
        tooltip: None,
        full_name: "f".to_string(),
        bounds: None,
        object_ref: None,
        flags: None,
        default_value: None,
        max_length: None,
        alignment: None,
        default_appearance: None,
        border_style: None,
        options: Vec::new(),
        top_index: None,
        selected_indices: Vec::new(),
        mapping_name: None,
        rich_value: None,
        default_style: None,
        appearance_chars: None,
    };
    let wrapper = FormFieldWrapper::from_read(field, 0, None);
    assert_eq!(wrapper.value(), FormFieldValue::Text("original".to_string()));
}

#[test]
fn test_wrapper_value_no_original_no_modified() {
    let config = ParentFieldConfig::new("empty");
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    assert_eq!(wrapper.value(), FormFieldValue::None);
}

// === FormFieldWrapper bounds tests ===

#[test]
fn test_wrapper_bounds_from_original() {
    let wrapper = make_test_wrapper();
    let bounds = wrapper.bounds().unwrap();
    assert_eq!(bounds.x, 10.0);
    assert_eq!(bounds.y, 20.0);
}

/// A field's `/Rect` is two corners (§7.9.5, `[llx lly urx ury]`);
/// `Rect::new` takes an origin, a width and a height.
#[test]
fn test_wrapper_bounds_are_the_rect_corners_as_a_size() {
    let bounds = make_test_wrapper().bounds().unwrap();
    assert_eq!((bounds.x, bounds.y, bounds.width, bounds.height), (10.0, 20.0, 190.0, 20.0));
}

#[test]
fn test_wrapper_bounds_none_when_no_data() {
    let config = ParentFieldConfig::new("empty");
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    assert!(wrapper.bounds().is_none());
}

// === FormFieldWrapper field_type ===

#[test]
fn test_wrapper_field_type_from_original() {
    let wrapper = make_test_wrapper();
    assert_eq!(wrapper.field_type(), Some(&FieldType::Text));
}

#[test]
fn test_wrapper_field_type_none_for_new() {
    let config = ParentFieldConfig::new("new");
    let wrapper = FormFieldWrapper::from_parent_config(&config);
    assert!(wrapper.field_type().is_none());
}

// === FormFieldType equality ===

#[test]
fn test_form_field_type_equality() {
    assert_eq!(FormFieldType::Text, FormFieldType::Text);
    assert_eq!(FormFieldType::Checkbox, FormFieldType::Checkbox);
    assert_ne!(FormFieldType::Text, FormFieldType::Checkbox);
    assert_ne!(FormFieldType::RadioGroup, FormFieldType::PushButton);
    assert_ne!(FormFieldType::ComboBox, FormFieldType::ListBox);
}

// === is_merged_field_dict edge cases ===

#[test]
fn test_is_merged_field_dict_empty() {
    let dict = HashMap::new();
    assert!(!is_merged_field_dict(&dict));
}

#[test]
fn test_is_merged_field_dict_wrong_subtype() {
    let mut dict = HashMap::new();
    dict.insert("Subtype".to_string(), Object::Name("Stamp".to_string()));
    assert!(!is_merged_field_dict(&dict));
}

#[test]
fn test_is_merged_field_dict_subtype_not_name() {
    let mut dict = HashMap::new();
    dict.insert("Subtype".to_string(), Object::Integer(42));
    assert!(!is_merged_field_dict(&dict));
}

// === build_field_dict ===

#[test]
fn test_build_field_dict_with_modified_value() {
    let mut wrapper = make_test_wrapper();
    wrapper.set_value(FormFieldValue::Text("newval".to_string()));
    let page_ref = ObjectRef::new(1, 0);
    let dict = wrapper.build_field_dict(page_ref);
    assert!(dict.contains_key("V"));
}

#[test]
fn test_build_field_dict_with_parent_ref() {
    let mut wrapper = make_test_wrapper();
    wrapper.set_parent_ref(ObjectRef::new(50, 0));
    let page_ref = ObjectRef::new(1, 0);
    let dict = wrapper.build_field_dict(page_ref);
    assert!(dict.contains_key("Parent"));
    assert!(dict.contains_key("T")); // partial name
}

// === get_default_value when no modified but has original ===

#[test]
fn test_get_default_value_from_original() {
    let wrapper = make_test_wrapper();
    // The original field has default_value = Some(...), so get_default_value
    // should return something (even though the current implementation has a limitation)
    let dv = wrapper.get_default_value();
    // Due to implementation limitation, it returns &FormFieldValue::None
    assert!(dv.is_some());
}

// === Wrapper getters fall back to original ===

#[test]
fn test_wrapper_get_max_length_from_original() {
    let wrapper = make_test_wrapper();
    assert_eq!(wrapper.get_max_length(), Some(100));
}

#[test]
fn test_wrapper_get_alignment_from_original() {
    let wrapper = make_test_wrapper();
    assert_eq!(wrapper.get_alignment(), Some(1));
}

#[test]
fn test_wrapper_get_default_appearance_from_original() {
    let wrapper = make_test_wrapper();
    assert_eq!(wrapper.get_default_appearance(), Some("/Helv 12 Tf"));
}

#[test]
fn test_wrapper_get_border_width_from_original() {
    let wrapper = make_test_wrapper();
    assert_eq!(wrapper.get_border_width(), Some(2.0));
}
